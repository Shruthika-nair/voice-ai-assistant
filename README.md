# Voice AI Assistant

A voice-powered AI assistant that listens to your question, transcribes it with **Whisper**, generates a response using an **LLM**, and reads it back with **text-to-speech** — all through a Gradio web interface.

## Pipeline

```
🎤 Voice Input
     │
     ▼
┌──────────────┐
│   Whisper    │  Speech-to-Text
│   (STT)      │
└──────┬───────┘
       │ Text
       ▼
┌──────────────┐
│    LLM       │  Response Generation
│ (Ollama /    │
│  OpenAI)     │
└──────┬───────┘
       │ Text
       ▼
┌──────────────┐
│    TTS       │  Text-to-Speech
│ (gTTS /      │
│  pyttsx3)    │
└──────┬───────┘
       │
       ▼
🔊 Audio Response
```

## Features

- **Speech-to-Text**: OpenAI Whisper (multiple model sizes: tiny → large)
- **LLM Generation**: Ollama (local, default) or OpenAI API
- **Text-to-Speech**: gTTS (Google) or pyttsx3 (offline)
- **Web UI**: Gradio interface with microphone recording, file upload, and text input
- **Multi-turn**: Maintains conversation context across exchanges
- **Dual input**: Supports both voice and text queries

## Project Structure

```
├── app.py               # Gradio web UI
├── transcriber.py       # Whisper STT module
├── assistant.py         # LLM response generation
├── tts_engine.py        # Text-to-speech module
├── config.py            # Settings and configuration
├── .env.example         # Environment variable template
└── requirements.txt
```

## Setup

```bash
# Clone the repo
git clone https://github.com/Shruthika-nair/voice-ai-assistant.git
cd voice-ai-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
```

### Whisper Setup

Whisper downloads its model automatically on first run. Available sizes:

| Model  | Parameters | English-only | Speed |
|--------|-----------|-------------|-------|
| tiny   | 39M       | ~32x        | Fastest |
| base   | 74M       | ~16x        | Fast |
| small  | 244M      | ~6x         | Medium |
| medium | 769M      | ~2x         | Slow |
| large  | 1550M     | 1x          | Slowest |

Set model size in `.env`:
```
WHISPER_MODEL=base
```

### LLM Backend

**Option A: Ollama (default — free, local)**
```bash
# Install Ollama: https://ollama.ai
ollama pull llama3.2

# .env (default)
LLM_BACKEND=ollama
OLLAMA_MODEL=llama3.2
```

**Option B: OpenAI**
```bash
# .env
LLM_BACKEND=openai
OPENAI_API_KEY=your-key-here
```

## Usage

```bash
python app.py
```

Opens a Gradio interface at `http://localhost:7860` with:
- **Microphone recording** — click record, ask your question, submit
- **File upload** — upload a .wav/.mp3 file
- **Text input** — type a question as a fallback

### Test Individual Modules

```bash
# Test Whisper transcription
python transcriber.py audio_file.wav

# Test LLM response
python assistant.py

# Test TTS synthesis
python tts_engine.py
```

## Tech Stack

- **[OpenAI Whisper](https://github.com/openai/whisper)** — Speech-to-text
- **[Ollama](https://ollama.ai/)** — Local LLM inference
- **[gTTS](https://gtts.readthedocs.io/)** — Google Text-to-Speech
- **[Gradio](https://gradio.app/)** — Web UI framework
- **[PyTorch](https://pytorch.org/)** — Deep learning backend

## License

MIT
