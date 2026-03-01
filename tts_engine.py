"""Text-to-Speech module with gTTS and pyttsx3 support."""

import os
import tempfile

import config


def synthesize_gtts(text, output_path=None):
    """Convert text to speech using Google TTS.

    Args:
        text: Text to convert to speech
        output_path: Optional path for the output audio file

    Returns:
        Path to the generated audio file
    """
    from gtts import gTTS

    if not output_path:
        output_path = os.path.join(tempfile.gettempdir(), "tts_output.mp3")

    tts = gTTS(text=text, lang=config.TTS_LANGUAGE, slow=False)
    tts.save(output_path)

    return output_path


def synthesize_pyttsx3(text, output_path=None):
    """Convert text to speech using pyttsx3 (offline).

    Args:
        text: Text to convert to speech
        output_path: Optional path for the output audio file

    Returns:
        Path to the generated audio file
    """
    import pyttsx3

    if not output_path:
        output_path = os.path.join(tempfile.gettempdir(), "tts_output.mp3")

    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.setProperty("volume", 0.9)

    engine.save_to_file(text, output_path)
    engine.runAndWait()

    return output_path


def synthesize(text, output_path=None):
    """Convert text to speech using the configured engine.

    Args:
        text: Text to convert to speech
        output_path: Optional path for the output audio file

    Returns:
        Path to the generated audio file
    """
    if not text or not text.strip():
        return None

    if config.TTS_ENGINE == "pyttsx3":
        return synthesize_pyttsx3(text, output_path)
    else:
        return synthesize_gtts(text, output_path)


if __name__ == "__main__":
    test_text = "Hello! I am your voice AI assistant. How can I help you today?"
    print(f"Synthesizing: {test_text}")
    print(f"Engine: {config.TTS_ENGINE}")

    path = synthesize(test_text)
    print(f"Audio saved to: {path}")
