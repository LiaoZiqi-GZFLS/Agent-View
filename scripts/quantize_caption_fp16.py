"""Shrink the OmniParser icon_caption (Florence-2) weights from fp32 to fp16.

Converts ``<weights-dir>/icon_caption_florence/model.safetensors`` in place,
halving it from ~1GB to ~540MB. The fp32 original is backed up to
``model.fp32.safetensors`` first (unless --no-backup). Captioning quality is
effectively unchanged; the loader requests fp16 on CUDA and upcasts to fp32 on
CPU, so the fp16 file is a drop-in replacement.

Usage:
    python scripts/quantize_caption_fp16.py                 # weights/ default
    python scripts/quantize_caption_fp16.py --weights-dir /path/to/weights
    python scripts/quantize_caption_fp16.py --no-backup     # skip fp32 backup

Pure safetensors + numpy — no torch, so it runs outside the pinned
requirements-caption.txt environment.
"""
import argparse
import os
import sys

# Make the src/ layout importable when run as a plain script.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_controller.perception.detectors.fp16_quantize import (  # noqa: E402
    convert_safetensors_to_fp16,
)


def _mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert OmniParser icon_caption weights to fp16 in place"
    )
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="do not keep the fp32 original as model.fp32.safetensors",
    )
    args = parser.parse_args()

    caption_dir = os.path.join(args.weights_dir, "icon_caption_florence")
    src = os.path.join(caption_dir, "model.safetensors")
    if not os.path.isfile(src):
        raise SystemExit(
            f"caption weights not found: {src}. Run "
            "scripts/download_omniparser_weights.py --caption first."
        )

    tmp = src + ".fp16.tmp"
    print(f"Converting {src} -> fp16 ...")
    stats = convert_safetensors_to_fp16(src, tmp)

    if stats["converted"] == 0:
        os.remove(tmp)
        print("Already fp16 (no float32 tensors). Nothing to do.")
        return

    backup = os.path.join(caption_dir, "model.fp32.safetensors")
    if args.no_backup:
        os.replace(tmp, src)
    elif os.path.exists(backup):
        # A prior run already preserved the fp32 original; keep it, drop src.
        os.remove(src)
        os.replace(tmp, src)
        print(f"  fp32 backup already exists at {backup} (kept)")
    else:
        os.replace(src, backup)
        os.replace(tmp, src)
        print(f"  fp32 backup saved to {backup}")

    print(
        f"Done. {stats['converted']} tensors -> fp16, {stats['kept']} kept. "
        f"{_mb(stats['bytes_in'])} -> {_mb(stats['bytes_out'])}"
    )


if __name__ == "__main__":
    main()
