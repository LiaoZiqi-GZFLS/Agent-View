"""Download OmniParser v2 weights into the local weights/ directory.

Usage:
    python scripts/download_omniparser_weights.py [--weights-dir weights]

Downloads icon_detect (YOLOv8, AGPL) and icon_caption (Florence-2, MIT) from
microsoft/OmniParser-v2.0, and renames the caption folder to
icon_caption_florence as the inference code expects.
"""
import argparse
import os
import shutil


REPO_ID = "microsoft/OmniParser-v2.0"
_FILES = [
    "icon_detect/train_args.yaml",
    "icon_detect/model.pt",
    "icon_detect/model.yaml",
    "icon_caption/config.json",
    "icon_caption/generation_config.json",
    "icon_caption/model.safetensors",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OmniParser v2 weights")
    parser.add_argument("--weights-dir", default="weights")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    for f in _FILES:
        print(f"Downloading {f} ...")
        hf_hub_download(repo_id=REPO_ID, filename=f, local_dir=args.weights_dir)

    # Inference code expects the caption folder named icon_caption_florence.
    src = os.path.join(args.weights_dir, "icon_caption")
    dst = os.path.join(args.weights_dir, "icon_caption_florence")
    if os.path.isdir(src):
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.move(src, dst)
        print(f"Renamed {src} -> {dst}")

    print("Done. Weights are in", args.weights_dir)


if __name__ == "__main__":
    main()
