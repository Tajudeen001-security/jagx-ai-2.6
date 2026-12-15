"""Native, dependency-light log-mel feature extraction for JagX audio experiments.

This deterministic signal-processing layer is not a speech model or recognizer.
It reads bounded mono PCM WAV files and produces log-mel frames using NumPy only.
"""
from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

from .audio_config import AudioConfig


def _hz_to_mel(value: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(value) / 700.0)


def _mel_to_hz(value: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (value / 2595.0) - 1.0)


def _mel_filterbank(sample_rate: int, fft_size: int, mel_bins: int) -> np.ndarray:
    low = float(_hz_to_mel(0.0))
    high = float(_hz_to_mel(sample_rate / 2))
    points = _mel_to_hz(np.linspace(low, high, mel_bins + 2))
    bins = np.floor((fft_size + 1) * points / sample_rate).astype(int)
    filters = np.zeros((mel_bins, fft_size // 2 + 1), dtype=np.float32)
    for index in range(mel_bins):
        left, center, right = bins[index:index + 3]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for frequency_bin in range(left, min(center, filters.shape[1])):
            filters[index, frequency_bin] = (frequency_bin - left) / (center - left)
        for frequency_bin in range(center, min(right, filters.shape[1])):
            filters[index, frequency_bin] = (right - frequency_bin) / (right - center)
    return filters


def read_mono_pcm16(path: str | Path, config: AudioConfig | None = None) -> np.ndarray:
    """Read a validated-duration, mono, 16-bit PCM WAV into float32 [-1, 1]."""
    config = config or AudioConfig()
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels() != 1 or audio.getsampwidth() != 2
                or audio.getcomptype() != "NONE"):
            raise ValueError("audio must be uncompressed mono 16-bit PCM WAV")
        if audio.getframerate() != config.sample_rate:
            raise ValueError(f"expected {config.sample_rate} Hz audio")
        frames = audio.getnframes()
        if frames <= 0 or frames > config.sample_rate * config.max_audio_seconds:
            raise ValueError("audio duration is empty or exceeds configured maximum")
        raw = audio.readframes(frames)
    if len(raw) != frames * 2:
        raise ValueError("WAV payload is truncated")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    return samples / 32768.0


def log_mel_spectrogram(
    samples: np.ndarray,
    config: AudioConfig | None = None,
    *,
    frame_length: int = 1024,
) -> np.ndarray:
    """Convert mono float waveform to [time, mel_bins] log-power features."""
    config = config or AudioConfig()
    if frame_length < 2 or frame_length & (frame_length - 1):
        raise ValueError("frame_length must be a power of two greater than one")
    if frame_length < config.frame_hop_samples:
        raise ValueError("frame_length cannot be smaller than frame hop")
    waveform = np.asarray(samples, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("audio samples must be a non-empty mono vector")
    if not np.isfinite(waveform).all():
        raise ValueError("audio samples must be finite")
    if waveform.size > config.sample_rate * config.max_audio_seconds:
        raise ValueError("audio samples exceed configured maximum duration")

    hop = config.frame_hop_samples
    if waveform.size < frame_length:
        waveform = np.pad(waveform, (0, frame_length - waveform.size))
    frame_count = 1 + math.ceil(max(0, waveform.size - frame_length) / hop)
    required = (frame_count - 1) * hop + frame_length
    if required > waveform.size:
        waveform = np.pad(waveform, (0, required - waveform.size))
    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_length)[::hop]
    frames = frames[:frame_count]
    window = np.hanning(frame_length).astype(np.float32)
    spectrum = np.fft.rfft(frames * window[None, :], axis=1)
    power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
    filters = _mel_filterbank(config.sample_rate, frame_length, config.mel_bins)
    mel_power = power @ filters.T
    return np.log(np.maximum(mel_power, 1e-10)).astype(np.float32)


def iter_log_mel_chunks(
    features: np.ndarray,
    *,
    chunk_frames: int,
) -> Iterator[np.ndarray]:
    """Yield ordered feature chunks without changing frame values or order."""
    values = np.asarray(features)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("features must be a non-empty [time, features] matrix")
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    for start in range(0, values.shape[0], chunk_frames):
        yield values[start:start + chunk_frames]


def extract_wav_log_mel(
    path: str | Path,
    config: AudioConfig | None = None,
    *,
    frame_length: int = 1024,
) -> np.ndarray:
    """Read a WAV and return deterministic log-mel features."""
    config = config or AudioConfig()
    return log_mel_spectrogram(
        read_mono_pcm16(path, config), config, frame_length=frame_length
    )
