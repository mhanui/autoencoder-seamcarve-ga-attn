import os, yaml, math, numpy as np
from PIL import Image
import torch
from torchvision import transforms
from seamcarve.model import build_model

def psnr(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    mse = np.mean((a-b)**2)
    return 99. if mse==0 else 20.0*math.log10(255.0/math.sqrt(mse))

def main(cfg_model="configs/model_taenet.yaml", ckpt="checkpoints/taenet.pt", img="samples/example.jpg"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = yaml.safe_load(open(cfg_model))
    model, device = build_model(mcfg["model"]["base_ch"], device)
    model.load_state_dict(torch.load(ckpt, map_location=device)); model.eval()

    tfm = transforms.ToTensor()
    im = Image.open(img).convert("RGB")
    x = tfm(im).unsqueeze(0).to(device)
    with torch.no_grad():
        E = model(x).squeeze().cpu().numpy() # (H,W) [0,1]

    Image.fromarray((E*255).astype(np.uint8)).save("energy.png")
    print("Saved energy.png")

if __name__ == "__main__":
    main()
