---
title: AI Study Assistant
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11.9"
app_file: app.py
pinned: false
---

# AI Study Assistant

An intelligent technical tutor built with LangChain, Groq, and Gradio.

## Features

- AI-powered technical explanations.
- Conversation memory.
- Streaming responses.
- Practical Python examples.
- Support for Machine Learning, Deep Learning, NLP, Computer Vision, and Generative AI.

## Technology Stack

- Python 3.11
- LangChain 1.5.2
- LangChain Core 1.9.2
- LangChain Groq 1.2.1
- Groq API
- Gradio 6.33.0

## Configuration

Add the following secret in your Hugging Face Space settings:

`GROQ_API_KEY`

To configure it:

1. Open your Hugging Face Space.
2. Go to **Settings**.
3. Open **Variables and secrets**.
4. Add `GROQ_API_KEY` as a Secret.
5. Save your changes.

Never commit your API key to the repository or expose it publicly.

## Running Locally

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Run the application:

```bash
python app.py
```

## Deployment

This project is deployed using Hugging Face Spaces with the Gradio SDK.

The language model runs through the Groq API, so a local GPU is not required.
