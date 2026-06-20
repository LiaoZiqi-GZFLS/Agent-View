"""Package OmniParser weights into release zips for GitHub Releases.

Produces two archives under dist/ so detection-only users can grab the small
one without the 1GB caption model:

    dist/icon_detect.zip            (~39 MB)  YOLOv8 detector
    dist/icon_caption_florence.zip  (~1.1 GB) Florence-2 captioner + code

Each zip's internal layout matches the target under weights/, i.e. the
icon_detect.zip extracts to icon_detect/..., so download_omniparser_weights.py
can unzip straight into the weights dir.

Usage:
    python scripts/package_weights.py [--weights-dir weights] [--out dist]
"""
import argparse
import os
import zipfile


# Folder name under weights/  ->  output zip name.
_PACKAGES = {
    "icon_detect": "icon_detect.zip",
    "icon_caption_florence": "icon_caption_florence.zip",
}


def _zip_dir(src_dir: str, arc_root: str, zip_path: str) -> None:
    """Zip src_dir, storing entries under arc_root/ inside the archive."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src_dir):
            for name in files:
                abs_path = os.path.join(root, name)
                rel = os.path.relpath(abs_path, src_dir)
                zf.write(abs_path, os.path.join(arc_root, rel))


def main() -> None:
    parser = argparse.ArgumentParser(description="Package OmniParser weights")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--out", default="dist")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    for folder, zip_name in _PACKAGES.items():
        src = os.path.join(args.weights_dir, folder)
        if not os.path.isdir(src):
            print(f"skip {folder}: not found at {src}")
            continue
        dst = os.path.join(args.out, zip_name)
        print(f"packing {src} -> {dst} ...")
        _zip_dir(src, folder, dst)
        size_mb = os.path.getsize(dst) / 1024 / 1024
        print(f"  done ({size_mb:.0f} MB)")

    print("All packages written to", args.out)


if __name__ == "__main__":
    main()
