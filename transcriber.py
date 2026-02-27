"""Whisper-based Speech-to-Text module."""

import whisper
import numpy as np
import torch

import config

# Global model cache
_model = None


def get_model():
    """Load and cache the Whisper model."""
    global _model
    if _model is None:
        print(f"Loading Whisper model: {config.WHISPER_MODEL}")
        _model = whisper.load_model(config.WHISPER_MODEL)
        print("Whisper model loaded successfully")
    return _model


def transcribe_audio(audio_path):
    """Transcribe an audio file to text using Whisper.

    Args:
        audio_path: Path to the audio file (wav, mp3, etc.)

    Returns:
        dict with 'text' (transcription) and 'language' (detected language)
    """
    model = get_model()

    result = model.transcribe(
        audio_path,
        fp16=torch.cuda.is_available(),
    )

    return {
        "text": result["text"].strip(),
        "language": result.get("language", "en"),
    }


def transcribe_numpy(audio_array, sample_rate=16000):
    """Transcribe audio from a numpy array.

    Args:
        audio_array: Numpy array of audio samples
        sample_rate: Sample rate of the audio

    Returns:
        dict with 'text' and 'language'
    """
    model = get_model()

    # Ensure correct format for Whisper
    if isinstance(audio_array, tuple):
        sample_rate, audio_array = audio_array

    # Convert to float32 and normalize
    audio = np.array(audio_array, dtype=np.float32)
    if audio.max() > 1.0:
        audio = audio / 32768.0  # Normalize int16 to float32

    # Convert stereo to mono if needed
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample to 16kHz if needed
    if sample_rate != 16000:
        duration = len(audio) / sample_rate
        target_length = int(duration * 16000)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, target_length),
            np.arange(len(audio)),
            audio,
        )

    result = model.transcribe(
        audio,
        fp16=torch.cuda.is_available(),
    )

    return {
        "text": result["text"].strip(),
        "language": result.get("language", "en"),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        result = transcribe_audio(sys.argv[1])
        print(f"Transcription: {result['text']}")
        print(f"Language: {result['language']}")
    else:
        print("Usage: python transcriber.py <audio_file>")
        print("Loading model to verify setup...")
        get_model()
        print("Setup OK!")
