
import os

import gradio as gr
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing. Add it to the Space Secrets.")


# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=api_key
)


# System Prompt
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


# Prompt Template
prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("placeholder", "{history}"),
    ("human", "{question}")
])


# Create LangChain Chain
chatbot_chain = prompt_template | llm


# Conversation Memory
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


# Gradio Chat Function
def gradio_chat(message, history, request: gr.Request):

    session_id = request.session_hash
    full_response = ""

    for chunk in chatbot_with_memory.stream(
        {"question": message},
        config={"configurable": {"session_id": session_id}}
    ):
        content = chunk.content

        if isinstance(content, str) and content.strip():
            full_response += content
            yield full_response

        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_content = item.get("text", "")

                    if text_content:
                        full_response += text_content
                        yield full_response

    if not full_response:
        yield "I couldn't generate a response. Please try again."


# Gradio Interface
demo = gr.ChatInterface(
    fn=gradio_chat,
    title="AI Study Assistant",
    description=(
        "Your personal AI tutor for Machine Learning, Deep Learning, "
        "NLP, Computer Vision, and Generative AI."
    ),
    examples=[
        "Explain Machine Learning with a practical example.",
        "What is the difference between CNN and RNN?",
        "Explain Gradient Descent mathematically.",
        "What is Retrieval-Augmented Generation (RAG)?"
    ]
)


if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=7860)
