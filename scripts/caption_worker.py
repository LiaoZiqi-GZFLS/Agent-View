"""Standalone Florence-2 caption worker for the bundled env-caption/ venv.

Runs in an isolated Python interpreter where transformers==4.49.0 is installed,
so the main Agent-Controller env can keep a modern transformers version.

Reads a single image and a JSON bbox list from CLI arguments, writes the
resulting captions as a JSON array to stdout. All diagnostics go to stderr.
"""
import argparse
import json
import logging
import sys
from typing import List, Tuple

from PIL import Image

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger(__name__)

_CAPTION_PROMPT = "<CAPTION>"


def _load_model(weights_path: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        weights_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=dtype,
    ).to(device)
    processor = AutoProcessor.from_pretrained(
        weights_path, trust_remote_code=True
    )
    return model, processor


def _caption_one(
    image: Image.Image,
    model,
    processor,
    device: str,
) -> str:
    import torch

    inputs = processor(
        text=_CAPTION_PROMPT, images=image, return_tensors="pt"
    ).to(device)
    pixel_values = inputs["pixel_values"].to(model.dtype)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=pixel_values,
            max_new_tokens=64,
            num_beams=1,
            do_sample=False,
        )
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Florence-2 icon caption worker")
    parser.add_argument("--image", required=True, help="Path to input PNG/JPG")
    parser.add_argument(
        "--bboxes-json",
        required=True,
        help='JSON array of [left, top, width, height] integer tuples',
    )
    parser.add_argument("--weights", required=True, help="Path to icon_caption_florence weights")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)

    try:
        bboxes: List[Tuple[int, int, int, int]] = json.loads(args.bboxes_json)
        image = Image.open(args.image).convert("RGB")
        model, processor = _load_model(args.weights, args.device)
        captions = [_caption_one(image.crop((l, t, l + w, t + h)), model, processor, args.device) for l, t, w, h in bboxes]
        print(json.dumps(captions, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("caption worker failed")
        # Emit a machine-readable error so the parent can log it if desired.
        print(json.dumps({"error": str(exc)}), file=sys.stdout)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
