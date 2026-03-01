"""Gradio UI for the Voice AI Assistant — speak, get a response, hear it back."""

import gradio as gr
import numpy as np
import tempfile
import os

from transcriber import transcribe_numpy, transcribe_audio
from assistant import get_response
from tts_engine import synthesize
import config

# Conversation history for multi-turn context
conversation_history = []


def process_audio(audio):
    """Full pipeline: STT → LLM → TTS.

    Args:
        audio: Audio input from Gradio (tuple of sample_rate, numpy array)

    Returns:
        Tuple of (transcription, llm_response, audio_file_path)
    """
    global conversation_history

    if audio is None:
        return "No audio received.", "Please record or upload audio.", None

    # Step 1: Transcribe audio with Whisper
    try:
        if isinstance(audio, str):
            # File path from upload
            result = transcribe_audio(audio)
        else:
            # Numpy array from microphone
            result = transcribe_numpy(audio)

        transcription = result["text"]

        if not transcription.strip():
            return "Could not detect speech.", "Please try again.", None

    except Exception as e:
        return f"Transcription error: {str(e)}", "", None

    # Step 2: Generate LLM response
    try:
        response_text = get_response(transcription, conversation_history)

        # Update conversation history (keep last 10 exchanges)
        conversation_history.append({"role": "user", "content": transcription})
        conversation_history.append({"role": "assistant", "content": response_text})
        if len(conversation_history) > 20:
            conversation_history = conversation_history[-20:]

    except Exception as e:
        return transcription, f"LLM error: {str(e)}", None

    # Step 3: Convert response to speech
    try:
        audio_path = synthesize(response_text)
    except Exception as e:
        return transcription, response_text, None

    return transcription, response_text, audio_path


def process_text(text_input):
    """Process a text query instead of audio.

    Args:
        text_input: Text question from the user

    Returns:
        Tuple of (transcription, llm_response, audio_file_path)
    """
    global conversation_history

    if not text_input.strip():
        return "", "Please enter a question.", None

    try:
        response_text = get_response(text_input, conversation_history)

        conversation_history.append({"role": "user", "content": text_input})
        conversation_history.append({"role": "assistant", "content": response_text})
        if len(conversation_history) > 20:
            conversation_history = conversation_history[-20:]

    except Exception as e:
        return text_input, f"Error: {str(e)}", None

    try:
        audio_path = synthesize(response_text)
    except Exception:
        audio_path = None

    return text_input, response_text, audio_path


def clear_history():
    """Clear conversation history."""
    global conversation_history
    conversation_history = []
    return "", "", None


# Build Gradio interface
with gr.Blocks(title="Voice AI Assistant") as demo:
    gr.Markdown("# Voice AI Assistant")
    gr.Markdown(
        "Speak or type a question — the AI will respond with text and audio. "
        f"Using **Whisper ({config.WHISPER_MODEL})** for STT, "
        f"**{config.LLM_BACKEND}** for generation, "
        f"and **{config.TTS_ENGINE}** for TTS."
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Input")
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Record or upload audio",
            )
            submit_audio_btn = gr.Button("Submit Audio", variant="primary")

            gr.Markdown("**Or type your question:**")
            text_input = gr.Textbox(
                label="Text Input",
                placeholder="Type your question here...",
                lines=2,
            )
            submit_text_btn = gr.Button("Submit Text")

        with gr.Column():
            gr.Markdown("### Output")
            transcription_output = gr.Textbox(
                label="Transcription (what you said)", interactive=False
            )
            response_output = gr.Textbox(
                label="AI Response", lines=5, interactive=False
            )
            audio_output = gr.Audio(label="Response Audio", type="filepath")

    clear_btn = gr.Button("Clear Conversation")

    # Wire up events
    submit_audio_btn.click(
        fn=process_audio,
        inputs=[audio_input],
        outputs=[transcription_output, response_output, audio_output],
    )

    submit_text_btn.click(
        fn=process_text,
        inputs=[text_input],
        outputs=[transcription_output, response_output, audio_output],
    )

    clear_btn.click(
        fn=clear_history,
        outputs=[transcription_output, response_output, audio_output],
    )


if __name__ == "__main__":
    demo.launch(share=False)
