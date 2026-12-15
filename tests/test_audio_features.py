from __future__ import annotations

import wave

import numpy as np
import pytest

from jagx.audio_features import (
    extract_wav_log_mel,
    iter_log_mel_chunks,
    log_mel_spectrogram,
    read_mono_pcm16,
)


def _write_wav(path, samples, rate=24000):
    pcm = np.asarray(samples, dtype="<i2")
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(pcm.tobytes())


def test_wav_extracts_finite_log_mel_features(tmp_path):
    path = tmp_path / "tone.wav"
    t = np.arange(4800) / 24000
    _write_wav(path, (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16))
    features = extract_wav_log_mel(path)
    assert features.ndim == 2
    assert features.shape[1] == 100
    assert features.shape[0] > 1
    assert np.isfinite(features).all()


def test_short_clip_is_padded_to_one_frame():
    features = log_mel_spectrogram(np.zeros(100, dtype=np.float32))
    assert features.shape == (1, 100)
    assert np.isfinite(features).all()


def test_feature_extraction_rejects_nonfinite_audio():
    with pytest.raises(ValueError, match="finite"):
        log_mel_spectrogram(np.array([0.0, np.nan], dtype=np.float32))


def test_feature_extraction_rejects_multichannel_matrix():
    with pytest.raises(ValueError, match="mono vector"):
        log_mel_spectrogram(np.zeros((10, 2), dtype=np.float32))


def test_wav_reader_rejects_wrong_sample_rate(tmp_path):
    path = tmp_path / "wrong.wav"
    _write_wav(path, np.zeros(1000, dtype=np.int16), rate=16000)
    with pytest.raises(ValueError, match="expected 24000 Hz"):
        read_mono_pcm16(path)


def test_streaming_feature_chunks_preserve_all_frames():
    features = np.arange(35, dtype=np.float32).reshape(7, 5)
    chunks = list(iter_log_mel_chunks(features, chunk_frames=3))
    assert [chunk.shape[0] for chunk in chunks] == [3, 3, 1]
    np.testing.assert_array_equal(np.concatenate(chunks), features)


def test_chunk_iterator_rejects_invalid_chunk_size():
    with pytest.raises(ValueError, match="positive"):
        list(iter_log_mel_chunks(np.ones((2, 3)), chunk_frames=0))
