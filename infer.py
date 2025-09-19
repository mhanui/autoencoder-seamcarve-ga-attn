import argparse, yaml, numpy as np
from PIL import Image
import torch
from torchvision import transforms
from seamcarve.model import build_model
from seamcarve.ga import optimize_horizontal
from seamcarve.keypoints import extract_keypoints_from_energy
from seamcarve.ops import remove_horizontal_seam

def predict_energy(model, pil_image, device):
    x = transforms.ToTensor()(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        E = model(x).squeeze().cpu().numpy()
    return E

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default="checkpoints/taenet.pt")
    ap.add_argument("--input", required=True)
    ap.add_argument("--target_h", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    model, device = build_model(cfg["model"]["base_ch"])
    model.load_state_dict(torch.load(args.ckpt, map_location=device)); model.eval()

    img = Image.open(args.input).convert("RGB")
    arr = np.array(img)
    H,W = arr.shape[:2]
    target_h = args.target_h or H

    while H > target_h:
        E = predict_energy(model, Image.fromarray(arr), device)
        centers, M = extract_keypoints_from_energy(E, nms_radius=3, clusters=200, window_size=9)
        seam = optimize_horizontal(E, pop=cfg["ga"]["pop_size"], gens=cfg["ga"]["generations"],
                                   pc=cfg["ga"]["pc"], pm=cfg["ga"]["pm"], k=cfg["ga"]["tournament_k"],
                                   window_mask=M, centers=centers, K_penalty=5.0, gamma_dist=0.1)
        arr = remove_horizontal_seam(arr, seam); H -= 1

    out = Image.fromarray(arr); out.save("resized.png")
    print("Saved resized.png")

if __name__ == "__main__":
    main()
