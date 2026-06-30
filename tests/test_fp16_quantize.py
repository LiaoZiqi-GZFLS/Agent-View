import numpy as np
import pytest

from agent_controller.perception.detectors.fp16_quantize import (
    convert_safetensors_to_fp16,
    tensors_to_fp16,
)


def test_tensors_to_fp16_casts_only_floats():
    src = {
        "w": np.ones((4, 4), dtype=np.float32),
        "idx": np.arange(3, dtype=np.int64),
    }
    out, converted, kept = tensors_to_fp16(src)

    assert out["w"].dtype == np.float16
    assert out["idx"].dtype == np.int64  # ints are left untouched
    assert converted == 1
    assert kept == 1


def test_tensors_to_fp16_is_idempotent_on_half():
    src = {"w": np.ones((2, 2), dtype=np.float16)}
    out, converted, kept = tensors_to_fp16(src)

    assert out["w"].dtype == np.float16
    assert converted == 0  # already half => nothing converted
    assert kept == 1


def test_convert_safetensors_round_trip(tmp_path):
    from safetensors.numpy import load_file, save_file

    src = tmp_path / "model.safetensors"
    dst = tmp_path / "model.fp16.safetensors"
    payload = {
        "a": (np.arange(16, dtype=np.float32) / 3.0).reshape(4, 4),
        "b": np.array([1, 2, 3], dtype=np.int64),
    }
    save_file(payload, str(src), metadata={"format": "pt"})

    stats = convert_safetensors_to_fp16(str(src), str(dst))

    reloaded = load_file(str(dst))
    assert reloaded["a"].dtype == np.float16
    assert reloaded["b"].dtype == np.int64
    # fp16 round-trips the small values within half-precision tolerance.
    np.testing.assert_allclose(
        reloaded["a"].astype(np.float32), payload["a"], atol=1e-2
    )
    assert stats["converted"] == 1
    assert stats["kept"] == 1
    assert stats["bytes_out"] < stats["bytes_in"]


def test_convert_safetensors_preserves_metadata(tmp_path):
    from safetensors import safe_open
    from safetensors.numpy import save_file

    src = tmp_path / "model.safetensors"
    dst = tmp_path / "out.safetensors"
    save_file(
        {"w": np.ones((2, 2), dtype=np.float32)},
        str(src),
        metadata={"format": "pt", "note": "keepme"},
    )

    convert_safetensors_to_fp16(str(src), str(dst))

    with safe_open(str(dst), framework="numpy") as f:
        meta = f.metadata()
    assert meta is not None
    assert meta.get("note") == "keepme"


def test_convert_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        convert_safetensors_to_fp16(
            str(tmp_path / "nope.safetensors"), str(tmp_path / "out.safetensors")
        )
