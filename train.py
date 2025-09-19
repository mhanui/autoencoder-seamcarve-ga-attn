import yaml, torch, random, numpy as np, os
from torch.utils.data import DataLoader
from torchvision import transforms
from seamcarve.model import build_model
from seamcarve.loss import energy_loss
from datasets.ucid import UCID
from datasets.bossbase import BOSSBase
from datasets.bows2 import BOWS2

import torch.nn.functional as F

def _sobel_kernels(device):
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=device).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=device).view(1,1,3,3)
    return kx, ky

@torch.no_grad()
def proxy_energy_from_image(img_batch):
    """Builds a proxy 'energy/saliency' target from raw RGB images in [0,1].
    Steps: grayscale -> slight blur -> Sobel gradient magnitude -> min-max normalize per-sample.
    Returns: [B,1,H,W] in [0,1]."""
    B,C,H,W = img_batch.shape
    device = img_batch.device
    gray = 0.2989*img_batch[:,0:1] + 0.5870*img_batch[:,1:2] + 0.1140*img_batch[:,2:3]
    gray = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)  # light blur
    kx, ky = _sobel_kernels(device)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx*gx + gy*gy + 1e-8)
    # normalize per-sample
    mag = mag.view(B, -1)
    mn = mag.min(dim=1, keepdim=True).values
    mx = mag.max(dim=1, keepdim=True).values
    mag = (mag - mn) / (mx - mn + 1e-8)
    mag = mag.view(B,1,H,W)
    return mag

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=False; torch.backends.cudnn.benchmark=True

def get_transforms(img_size, train=True):
    t = []
    if train: t += [transforms.RandomHorizontalFlip(p=0.5)]
    t += [transforms.Resize((img_size, img_size)), transforms.ToTensor()]
    return transforms.Compose(t)

def build_dataset(cfg_data, split, transform):
    name = cfg_data["name"].lower()
    root = cfg_data["root"]
    if name == "ucid": return UCID(root, split, transform)
    if name == "bossbase": return BOSSBase(root, split, transform)
    if name == "bows2": return BOWS2(root, split, transform)
    raise ValueError(f"Unknown dataset: {name}")

def main(cfg_path="configs/default.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    os.makedirs("checkpoints", exist_ok=True)
    set_seed(cfg.get("seed",42))
    device = cfg.get("device","cuda" if torch.cuda.is_available() else "cpu")

    tr = get_transforms(cfg["train"]["img_size"], True)
    vl = get_transforms(cfg["train"]["img_size"], False)
    d_train = build_dataset(cfg["data"], "train", tr)
    d_val   = build_dataset(cfg["data"], "val",   vl)

    dl_train = DataLoader(d_train, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"])
    dl_val   = DataLoader(d_val,   batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"])

    model, device = build_model(cfg["model"]["base_ch"], device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg["train"]["lr_decay_step"], gamma=cfg["train"]["lr_decay_gamma"])

    for epoch in range(cfg["train"]["epochs"]):
        model.train(); loss_avg=0.0
        for imgs, gt in dl_train:
            imgs = imgs.to(device)
            # NOTE: replace target with your actual GT energy/saliency if available
            target = proxy_energy_from_image(imgs)
            pred = model(imgs)
            loss = energy_loss(pred, target, cfg["loss"]["lambda_l1"], cfg["loss"]["lambda_ssim"])
            opt.zero_grad(); loss.backward(); opt.step()
            loss_avg += loss.item()
        sch.step()
        print(f"Epoch {epoch+1}/{cfg['train']['epochs']}  loss={loss_avg/len(dl_train):.4f}")
    torch.save(model.state_dict(), "checkpoints/taenet.pt")
    print("Saved to checkpoints/taenet.pt")

if __name__ == "__main__":
    main()
