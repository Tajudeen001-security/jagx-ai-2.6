import pytest

from jagx.audio_config import AudioConfig


def test_native_audio_config_loads_from_repository_config():
    config = AudioConfig.load("configs/jagx-audio-native.json")
    assert config.sample_rate == 24000
    assert config.streaming_chunk_ms == 500
    assert config.implementation_status == "specification_only"
    assert config.allow_voice_cloning is False


def test_audio_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown audio config keys"):
        AudioConfig.from_dict({"surprise": True})


def test_audio_config_requires_consent_and_license_metadata():
    with pytest.raises(ValueError, match="consent and license"):
        AudioConfig.from_dict({"require_dataset_consent": False})


def test_audio_config_rejects_voice_cloning_until_safety_gates_exist():
    with pytest.raises(ValueError, match="voice cloning is disabled"):
        AudioConfig.from_dict({"allow_voice_cloning": True})


def test_audio_config_rejects_invalid_streaming_chunk():
    with pytest.raises(ValueError, match="streaming chunk"):
        AudioConfig.from_dict({"max_audio_seconds": 1, "streaming_chunk_ms": 1500})


def test_audio_config_round_trip(tmp_path):
    path = tmp_path / "audio.json"
    original = AudioConfig()
    original.save(path)
    assert AudioConfig.load(path) == original
