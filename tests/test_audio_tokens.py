import numpy as np
import pytest

from jagx.audio_tokens import (
    build_scalar_codec_manifest, decode_acoustic_tokens, encode_acoustic_tokens,
    validate_codec_manifest,
)


def _manifest():
    return build_scalar_codec_manifest(
        sample_rate=24000, frame_hop_samples=256, feature_bins=3,
        feature_min=[-8.0, -7.0, -6.0], feature_max=[2.0, 3.0, 4.0],
    )


def test_manifest_checksum_and_validation():
    manifest = _manifest()
    assert validate_codec_manifest(manifest)["manifest_sha256"] == manifest["manifest_sha256"]


def test_encode_decode_is_bounded_and_approximately_reversible():
    manifest = _manifest()
    features = np.array([[-8.0, -2.0, 4.0], [0.0, 3.0, -6.0]], dtype=np.float32)
    record = encode_acoustic_tokens(
        features, manifest, audio_sha256="a" * 64, language="en-NG", speaker_id="spk_001"
    )
    restored = decode_acoustic_tokens(record, manifest)
    assert record["frame_count"] == 2
    assert record["token_ids"][0][0] == 0
    assert record["token_ids"][0][2] == 255
    assert np.max(np.abs(restored - features)) <= 10.0 / 255.0 + 1e-5


def test_encode_rejects_nonfinite_features():
    with pytest.raises(ValueError, match="finite"):
        encode_acoustic_tokens(
            np.array([[np.nan, 0, 1]]), _manifest(),
            audio_sha256="a" * 64, language="en-NG", speaker_id="spk_001"
        )


def test_encode_requires_matching_feature_dimension():
    with pytest.raises(ValueError, match="feature_bins"):
        encode_acoustic_tokens(
            np.ones((2, 2)), _manifest(),
            audio_sha256="a" * 64, language="en-NG", speaker_id="spk_001"
        )


def test_manifest_tampering_is_detected():
    manifest = _manifest()
    manifest["feature_min"][0] = -9.0
    with pytest.raises(ValueError, match="checksum"):
        validate_codec_manifest(manifest)


def test_decode_rejects_out_of_range_token_ids():
    manifest = _manifest()
    record = encode_acoustic_tokens(
        np.zeros((1, 3)), manifest, audio_sha256="b" * 64,
        language="en-NG", speaker_id="spk_002"
    )
    record["token_ids"][0][0] = 256
    with pytest.raises(ValueError, match="outside"):
        decode_acoustic_tokens(record, manifest)
