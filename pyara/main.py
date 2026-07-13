"""High-level public inference API for PyAra."""

from __future__ import annotations

from pathlib import Path

from .audio_prepare import prediction, prepare_signal
from .config import CFG
from .model import model_eval


def predict_audio(
    file_path: str | Path,
    print_probability: bool = False,
    pitch_shift: float = 0,
    width: int = CFG.width,
    sample_rate: int = CFG.SAMPLE_RATE,
    spec_type: str | None = None,
):
    """Predict whether an audio file is genuine or synthesized.

    Returns:
        - `0` for genuine speech
        - `1` for synthesized speech
        - when `print_probability=True`, returns a formatted string with both
          class label and the model probability for the synthesized class.
    """
    model = model_eval()
    signal = prepare_signal(
        file_path,
        pitch_shift=pitch_shift,
        width=width,
        sample_rate=sample_rate,
        spec_type=spec_type,
    )

    prediction_of_model, probability = prediction(model, signal)
    if print_probability:
        return f"Answer: {prediction_of_model}; Synthesized probability: {probability:.4f}"
    return prediction_of_model


if __name__ == "__main__":
    print(predict_audio("tests/test_audio/real_0.wav", print_probability=True, pitch_shift=10))
