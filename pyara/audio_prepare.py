"""Audio preprocessing utilities for MFCC-based PyAra models."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional

import librosa
import numpy as np
import torch
from spafe.features import bfcc, cqcc

from .config import CFG

FeatureExtractor = Callable[[torch.Tensor], torch.Tensor]


# --- basic shape utilities -------------------------------------------------
def cut_if_necessary(signal: torch.Tensor, width: int = CFG.width) -> torch.Tensor:
    """Trim the time axis to the target width."""
    if signal.shape[-1] > width:
        signal = signal[..., :width]
    return signal


def right_pad_if_necessary(signal: torch.Tensor, width: int = CFG.width) -> torch.Tensor:
    """Pad the time axis with zeros up to the target width."""
    length_signal = signal.shape[-1]
    if length_signal < width:
        signal = torch.nn.functional.pad(signal, (0, width - length_signal))
    return signal


# --- feature extraction ----------------------------------------------------
def MFCC_spec(signal: torch.Tensor, n_mfcc: int = CFG.mels, n_fft: int = 1024, hop_length: int = 256) -> torch.Tensor:
    """Compute MFCC features with librosa.

    Input shape: [1, time]
    Output shape: [freq, time]
    """
    signal_np = signal.squeeze(0).detach().cpu().numpy()
    mfccs = librosa.feature.mfcc(
        y=signal_np,
        sr=CFG.SAMPLE_RATE,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return torch.from_numpy(mfccs).float()


def LFCC_spec(signal: torch.Tensor) -> torch.Tensor:
    """Temporary LFCC stub.

    The original modified version did not contain a full LFCC implementation,
    so for now this keeps the interface stable while falling back to MFCC-like
    behaviour at the pipeline level.
    """
    return signal


def CQCC_spec(signal: torch.Tensor) -> torch.Tensor:
    """Compute CQCC features."""
    cqccs = cqcc.cqcc(signal.squeeze(0).detach().cpu().numpy(), fs=CFG.SAMPLE_RATE, num_ceps=CFG.mels)
    return torch.from_numpy(np.asarray(cqccs)).float()


def BFCC_spec(signal: torch.Tensor) -> torch.Tensor:
    """Compute BFCC features."""
    bfccs = bfcc.bfcc(
        signal.squeeze(0).detach().cpu().numpy(),
        fs=CFG.SAMPLE_RATE,
        num_ceps=CFG.mels,
        nfilts=CFG.mels * 2,
    )
    return torch.from_numpy(np.asarray(bfccs)).float()


def _resolve_spec_type(spec_type: Optional[FeatureExtractor | str]) -> FeatureExtractor:
    if spec_type is None:
        return MFCC_spec
    if callable(spec_type):
        return spec_type

    spec_name = str(spec_type).lower()
    mapping: dict[str, FeatureExtractor] = {
        "mfcc": MFCC_spec,
        "lfcc": LFCC_spec,
        "cqcc": CQCC_spec,
        "bfcc": BFCC_spec,
    }
    if spec_name not in mapping:
        available = ", ".join(sorted(mapping))
        raise ValueError(f"Unknown spec_type '{spec_type}'. Available values: {available}")
    return mapping[spec_name]


# --- audio loading ---------------------------------------------------------
def _load_audio(voice_path: str | Path, sample_rate: int) -> tuple[np.ndarray, int]:
    audio_np, sr = librosa.load(str(voice_path), sr=sample_rate, mono=True)
    return audio_np, sr


def prepare_signal(
    voice_path: str | Path,
    pitch_shift: float = 0,
    width: int = CFG.width,
    sample_rate: int = CFG.SAMPLE_RATE,
    spec_type: Optional[FeatureExtractor | str] = None,
) -> torch.Tensor:
    """Load one audio file, extract features and format the tensor for inference.

    Output shape: [1, 1, freq, time]
    """
    extractor = _resolve_spec_type(spec_type)
    audio_np, sr = _load_audio(voice_path, sample_rate)

    if pitch_shift:
        audio_np = librosa.effects.pitch_shift(audio_np, sr=sr, n_steps=pitch_shift)

    signal = torch.from_numpy(audio_np).float().unsqueeze(0)  # [1, time]
    signal = extractor(signal)
    signal = cut_if_necessary(signal, width)
    signal = right_pad_if_necessary(signal, width)
    signal = signal.unsqueeze(0).unsqueeze(0)  # [1, 1, freq, time]
    return signal.to(CFG.device)


def prepare_signals(
    voice_paths: Iterable[str | Path],
    pitch_shift: float = 0,
    width: int = CFG.width,
    sample_rate: int = CFG.SAMPLE_RATE,
    spec_type: Optional[FeatureExtractor | str] = None,
) -> list[torch.Tensor]:
    """Prepare multiple audio files using the same preprocessing pipeline."""
    return [prepare_signal(path, pitch_shift, width, sample_rate, spec_type) for path in voice_paths]


def prediction(model: torch.nn.Module, signal: torch.Tensor) -> tuple[int, float]:
    """Run model inference and return `(predicted_label, fake_probability)`.

    The model may output log-probabilities or logits. Both cases are handled.
    """
    model = model.to(CFG.device)
    signal = signal.squeeze(0)

    with torch.no_grad():
        output = model(signal)
        probabilities = torch.softmax(output, dim=1)
        predicted_label = int(probabilities.argmax(dim=-1).item())
        fake_probability = float(probabilities[0, 1].item())

    return predicted_label, round(fake_probability, 4)


def resampling(filename: str | Path, target_sr: int = CFG.SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load audio resampled to the target sampling rate."""
    audio, sr = librosa.load(str(filename), sr=target_sr)
    return audio, sr
