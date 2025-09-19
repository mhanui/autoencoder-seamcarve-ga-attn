import os, glob, shutil
from pathlib import Path

def main(src_root="raw/UCID", dst_root="data/UCID"):
    dst_images = Path(dst_root) / "images"
    dst_images.mkdir(parents=True, exist_ok=True)
    exts = ["*.jpg","*.jpeg","*.png","*.bmp","*.ppm","*.tif","*.tiff"]
    src_files = []
    for e in exts:
        src_files.extend(glob.glob(os.path.join(src_root, "**", e), recursive=True))
    assert len(src_files) > 0, "No images found in raw UCID path!"
    for i, fp in enumerate(sorted(src_files)):
        ext = os.path.splitext(fp)[1].lower()
        out = dst_images / f"ucid_{i:06d}{ext}"
        shutil.copy2(fp, out)
    print(f"Copied {len(src_files)} files to {dst_images}")

if __name__ == "__main__":
    main()
