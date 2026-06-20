import logging
import os
from typing import List, Optional, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

_CAPTION_PROMPT = "<CAPTION>"


class IconCaptioner:
    """Florence-2 (OmniParser icon_caption) wrapper with lazy loading.

    Loads ``weights/icon_caption_florence`` on first ``caption`` call.
    Florence-2 is a trust_remote_code model; we force ``attn_implementation=
    "sdpa"`` to avoid a hard flash_attn dependency on Python 3.13.
    """

    def __init__(self, weights_path: str, device: str = "cpu"):
        self.weights_path = weights_path
        self.device = device
        self._model: Optional[object] = None
        self._processor: Optional[object] = None

    def _load(self) -> None:
        if not os.path.exists(self.weights_path):
            raise RuntimeError(
                f"icon_caption weights not found at {self.weights_path}. "
                "Run scripts/download_omniparser_weights.py first."
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for OmniParser captioning. "
                "Install them, or disable captioning via "
                "OMNIPARSER_ENABLE_CAPTION=false."
            ) from exc

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            self.weights_path,
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=dtype,
        ).to(self.device)
        self._processor = AutoProcessor.from_pretrained(
            self.weights_path, trust_remote_code=True
        )

    def caption(
        self, image: Image.Image, bboxes: List[Tuple[int, int, int, int]]
    ) -> List[str]:
        """Return a functional caption for each (left, top, width, height) bbox."""
        if not bboxes:
            return []
        if self._model is None:
            self._load()

        captions: List[str] = []
        for (left, top, w, h) in bboxes:
            crop = image.crop((left, top, left + w, top + h))
            captions.append(self._caption_one(crop))
        return captions

    def _caption_one(self, crop: Image.Image) -> str:
        import torch

        inputs = self._processor(
            text=_CAPTION_PROMPT, images=crop, return_tensors="pt"
        ).to(self.device)
        # pixel_values must match the model's weight dtype (float16 on CUDA),
        # while input_ids stay integer. Casting only the float tensor avoids the
        # "Input type (float) and bias type (Half)" mismatch under fp16.
        pixel_values = inputs["pixel_values"].to(self._model.dtype)
        with torch.no_grad():
            generated_ids = self._model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=pixel_values,
                max_new_tokens=64,
                num_beams=1,
                do_sample=False,
            )
        text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return text.strip()
