import os, glob
from pathlib import Path
from PIL import Image

def main(src_root="raw/BOSSBase", dst_root="data/BOSSBase", to_rgb=True):
    dst_images = Path(dst_root) / "images"
    dst_images.mkdir(parents=True, exist_ok=True)
    src_files = glob.glob(os.path.join(src_root, "**", "*.pgm"), recursive=True)
    if not src_files:
        for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.tif","*.tiff"):
            src_files.extend(glob.glob(os.path.join(src_root, "**", ext), recursive=True))
    assert len(src_files) > 0, "No images found in raw BOSSBase path!"
    for i, fp in enumerate(sorted(src_files)):
        img = Image.open(fp)
        if to_rgb:
            if img.mode != "RGB": img = img.convert("RGB")
        else:
            if img.mode != "L": img = img.convert("L")
        out = dst_images / f"boss_{i:06d}.png"
        img.save(out)
    print(f"Wrote {len(src_files)} images to {dst_images} (to_rgb={to_rgb})")

if __name__ == "__main__":
    main()
