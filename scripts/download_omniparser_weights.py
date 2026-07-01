"""Download OmniParser v2 weights into the local weights/ directory.

Primary source is a GitHub Release that hosts pre-packaged zips (fast, no HF
rate limits, China-friendly). Falls back to downloading individual files from
Hugging Face (``microsoft/OmniParser-v2.0``) when ``--source hf`` is given.

Usage:
    python scripts/download_omniparser_weights.py                 # detect + caption (defaults)
    python scripts/download_omniparser_weights.py --no-caption    # detect only
    python scripts/download_omniparser_weights.py --no-detect     # caption only
    python scripts/download_omniparser_weights.py --source hf     # HF fallback

The GitHub Release base URL is read from the OMNIPARSER_RELEASE_BASE env var or
the --release-base flag, e.g.:
    https://github.com/<owner>/<repo>/releases/download/<tag>
"""
import argparse
import io
import json
import os
import shutil
import urllib.request
import zipfile


# --- GitHub Release source -------------------------------------------------

# Override via --release-base or OMNIPARSER_RELEASE_BASE. Left as a placeholder
# so it is obvious when it has not been configured yet.
DEFAULT_RELEASE_BASE = os.environ.get(
    "OMNIPARSER_RELEASE_BASE",
    "https://github.com/LiaoZiqi-GZFLS/omniparser-weights/releases/download/v2.0",
)

_ZIPS = {
    "detect": "icon_detect.zip",
    "caption": "icon_caption_florence.zip",
}

# --- Hugging Face fallback source ------------------------------------------

REPO_ID = "microsoft/OmniParser-v2.0"
_HF_FILES = [
    "icon_detect/train_args.yaml",
    "icon_detect/model.pt",
    "icon_detect/model.yaml",
    "icon_caption/config.json",
    "icon_caption/generation_config.json",
    "icon_caption/model.safetensors",
]


def _download_and_extract(url: str, weights_dir: str) -> None:
    """Stream a zip from url and extract it into weights_dir."""
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as resp:  # noqa: S310 - trusted release URL
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(weights_dir)
    print(f"  extracted into {weights_dir}")


def _fix_caption_auto_map(weights_dir: str) -> None:
    """Strip the remote-repo prefix from the caption config's auto_map.

    Florence-2's config points auto_map at ``microsoft/Florence-2-base-ft--...``
    which forces a network lookup. Rewriting to bare local references makes the
    model load fully offline from the files shipped alongside it.
    """
    cfg = os.path.join(weights_dir, "icon_caption_florence", "config.json")
    if not os.path.isfile(cfg):
        return
    with open(cfg, encoding="utf-8") as f:
        data = json.load(f)
    auto_map = data.get("auto_map")
    if not isinstance(auto_map, dict):
        return
    changed = False
    for key, value in list(auto_map.items()):
        if isinstance(value, str) and "--" in value:
            auto_map[key] = value.split("--", 1)[1]
            changed = True
    if changed:
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print("  fixed icon_caption_florence/config.json auto_map -> local refs")


def _download_from_release(base: str, detect: bool, caption: bool, weights_dir: str) -> None:
    if "OWNER/REPO" in base:
        raise SystemExit(
            "Release base URL is not configured. Pass --release-base "
            "https://github.com/<owner>/<repo>/releases/download/<tag> or set "
            "OMNIPARSER_RELEASE_BASE."
        )
    os.makedirs(weights_dir, exist_ok=True)
    if detect:
        _download_and_extract(f"{base}/{_ZIPS['detect']}", weights_dir)
    if caption:
        _download_and_extract(f"{base}/{_ZIPS['caption']}", weights_dir)
        _fix_caption_auto_map(weights_dir)


def _download_from_hf(weights_dir: str, detect: bool = True, caption: bool = True) -> None:
    from huggingface_hub import hf_hub_download

    for f in _HF_FILES:
        is_detect = f.startswith("icon_detect/")
        is_caption = f.startswith("icon_caption/")
        if is_detect and not detect:
            continue
        if is_caption and not caption:
            continue
        print(f"Downloading {f} ...")
        hf_hub_download(repo_id=REPO_ID, filename=f, local_dir=weights_dir)

    # Inference code expects the caption folder named icon_caption_florence.
    if caption:
        src = os.path.join(weights_dir, "icon_caption")
        dst = os.path.join(weights_dir, "icon_caption_florence")
        if os.path.isdir(src):
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.move(src, dst)
            print(f"Renamed {src} -> {dst}")
        print(
            "NOTE: HF source ships only model.safetensors for caption; the "
            "Florence-2 code/processor files must be added separately for "
            "captioning to work. The GitHub Release source bundles them."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OmniParser v2 weights")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument(
        "--source",
        choices=["release", "hf"],
        default="release",
        help="release: GitHub Release zips (default); hf: Hugging Face files",
    )
    parser.add_argument(
        "--detect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fetch the icon detection model (default: True)",
    )
    parser.add_argument(
        "--caption",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fetch the Florence-2 caption model (default: True)",
    )
    parser.add_argument("--release-base", default=DEFAULT_RELEASE_BASE)
    args = parser.parse_args()

    if args.source == "release":
        _download_from_release(
            args.release_base, args.detect, args.caption, args.weights_dir
        )
    else:
        _download_from_hf(args.weights_dir, detect=args.detect, caption=args.caption)

    print("Done. Weights are in", args.weights_dir)


if __name__ == "__main__":
    main()
