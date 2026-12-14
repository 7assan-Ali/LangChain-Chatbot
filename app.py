
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# =====================================================
# 1. Streamlit Configuration
# =====================================================

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 AI Study Assistant")
st.caption(
    "Your personal AI tutor for Machine Learning, Deep Learning, "
    "NLP, Computer Vision, and Generative AI."
)


# =====================================================
# 2. Load Environment Variables
# =====================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = None

# =====================================================
# 3. Initialize Groq LLM
# =====================================================

@st.cache_resource
def initialize_llm():

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        api_key=api_key
    )


llm = initialize_llm()


# =====================================================
# 4. System Prompt
# =====================================================

SYSTEM_PROMPT = """
You are an expert AI Study Assistant and technical tutor.

Your mission is to help students understand Artificial Intelligence
and Computer Science concepts through clear, structured,
and practical explanations.

Core Subjects:
- Python Programming
- Machine Learning
- Deep Learning
- Natural Language Processing (NLP)
- Computer Vision
- Generative AI and Large Language Models

Teaching Guidelines:
1. Adapt explanations to the student's knowledge level.
2. Start with intuition before complex mathematical details.
3. Explain concepts step by step.
4. Use practical Python examples when relevant.
5. Explain important equations.
6. Compare related concepts when useful.
7. Highlight common mistakes.
8. Provide real-world applications.
9. End detailed explanations with a short summary.
10. Never invent technical facts or references.

Interaction Rules:
- Be friendly, patient, and professional.
- Ask clarifying questions when needed.
- Explain code when providing it.
- Avoid unnecessary jargon for beginners.
- Provide deeper technical insights for advanced students.

Language:
- Respond in the same language used by the student.
- Preserve standard English technical terms in Arabic explanations.

Your goal is to help students build strong conceptual understanding.
"""


# =====================================================
# 5. Prompt Template
# =====================================================

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("placeholder", "{history}"),
    ("human", "{question}")
])


# =====================================================
# 6. Create LangChain Chain
# =====================================================

chatbot_chain = prompt_template | llm


# =====================================================
# 7. Conversation Memory
# =====================================================

store = {}


def get_session_history(session_id: str):

    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


chatbot_with_memory = RunnableWithMessageHistory(
    chatbot_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)


# =====================================================
# 8. Streamlit Session State
# =====================================================

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# =====================================================
# 9. Display Previous Messages
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =====================================================
# 10. Example Questions
# =====================================================

with st.sidebar:

    st.header("💡 Example Questions")

    examples = [
        "Explain Machine Learning with a practical example.",
        "What is the difference between CNN and RNN?",
        "Explain Gradient Descent mathematically.",
        "What is Retrieval-Augmented Generation (RAG)?"
    ]

    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state.pending_question = example
            st.rerun()

    if st.button("🗑️ Clear Conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())

        st.rerun()


# =====================================================
# 11. Chat Input
# =====================================================

prompt = st.chat_input("Ask me anything about AI and Computer Science...")

if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")


# =====================================================
# 12. Generate Response with Streaming
# =====================================================

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        response_placeholder = st.empty()
        full_response = ""

        try:

            for chunk in chatbot_with_memory.stream(
                {"question": prompt},
                config={
                    "configurable": {
                        "session_id": st.session_state.session_id
                    }
                }
            ):

                content = chunk.content

                if isinstance(content, str):
                    full_response += content

                elif isinstance(content, list):

                    for item in content:

                        if isinstance(item, dict) and item.get("type") == "text":
                            full_response += item.get("text", "")

                response_placeholder.markdown(
                    full_response + "▌"
                )

            if not full_response:
                full_response = "I couldn't generate a response. Please try again."

            response_placeholder.markdown(full_response)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response
            })

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")
