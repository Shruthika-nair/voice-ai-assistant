"""LLM response generation module."""

import ollama as ollama_client
from openai import OpenAI

import config


def get_response_ollama(user_message, conversation_history=None):
    """Generate a response using Ollama (local LLM)."""
    messages = [{"role": "system", "content": config.SYSTEM_PROMPT}]

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_message})

    response = ollama_client.chat(
        model=config.OLLAMA_MODEL,
        messages=messages,
    )

    return response["message"]["content"]


def get_response_openai(user_message, conversation_history=None):
    """Generate a response using OpenAI API."""
    if not config.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required for OpenAI backend")

    client = OpenAI(api_key=config.OPENAI_API_KEY)

    messages = [{"role": "system", "content": config.SYSTEM_PROMPT}]

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    )

    return response.choices[0].message.content


def get_response(user_message, conversation_history=None):
    """Route to the configured LLM backend."""
    if config.LLM_BACKEND == "openai":
        return get_response_openai(user_message, conversation_history)
    else:
        return get_response_ollama(user_message, conversation_history)


if __name__ == "__main__":
    print(f"Using backend: {config.LLM_BACKEND}")
    test_messages = [
        "Hello! What can you help me with?",
        "What is the capital of France?",
        "Tell me a fun fact about space.",
    ]

    for msg in test_messages:
        print(f"\nUser: {msg}")
        try:
            response = get_response(msg)
            print(f"Assistant: {response}")
        except Exception as e:
            print(f"Error: {e}")
