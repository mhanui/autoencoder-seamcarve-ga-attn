import os, glob
from PIL import Image
from torch.utils.data import Dataset

class BOSSBase(Dataset):
    """
    BOSSBase dataset loader.
    Expects: data/BOSSBase/images/*.{pgm,png,jpg,...}
    Converts to RGB by default.
    """
    def __init__(self, root, split="train", transform=None, split_ratio=(0.8,0.1,0.1)):
        self.root = root
        self.transform = transform
        imgs_dir = os.path.join(root, "images")
        paths = []
        for ext in ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff","*.pgm"):
            paths.extend(glob.glob(os.path.join(imgs_dir, ext)))
        paths = sorted(paths)
        n = len(paths); a = int(split_ratio[0]*n); b = a + int(split_ratio[1]*n)
        if split=="train": self.paths = paths[:a]
        elif split=="val": self.paths = paths[a:b]
        else: self.paths = paths[b:]

    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, None
