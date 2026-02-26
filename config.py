"""Configuration for the Voice AI Assistant."""

import os
from dotenv import load_dotenv

load_dotenv()

# Whisper STT settings
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")  # tiny, base, small, medium, large

# LLM Backend: "ollama" or "openai"
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")

# Ollama settings
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# OpenAI settings (optional)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

# TTS settings
TTS_ENGINE = os.getenv("TTS_ENGINE", "gtts")  # "gtts" or "pyttsx3"
TTS_LANGUAGE = "en"

# System prompt for the assistant
SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant. "
    "Keep your responses brief and conversational since they will be spoken aloud. "
    "Aim for 2-3 sentences unless the user asks for a detailed explanation."
)
