
import os, csv, yaml, argparse, math
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from seamcarve.model import build_model
from seamcarve.ga import optimize_horizontal
from seamcarve.keypoints import extract_keypoints_from_energy
from seamcarve.ops import remove_horizontal_seam

def ssim(img1, img2):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(img1.transpose(2,0,1)).unsqueeze(0).float()/255.
    y = torch.from_numpy(img2.transpose(2,0,1)).unsqueeze(0).float()/255.
    # window 11 gaussian
    def _gauss(win, sigma, device):
        coords = torch.arange(win, device=device).float() - win // 2
        g = torch.exp(-(coords**2)/(2*sigma**2)); g = (g/g.sum()).unsqueeze(0)
        w = g.t() @ g; return (w/w.sum())
    def _ssim_map(x,y,w,C1=0.01**2,C2=0.03**2):
        pad = w.shape[-1]//2; w = w.unsqueeze(0).unsqueeze(0)
        mu_x = F.conv2d(x,w,padding=pad,groups=x.shape[1])
        mu_y = F.conv2d(y,w,padding=pad,groups=y.shape[1])
        mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x*mu_y
        sig_x2 = F.conv2d(x*x,w,padding=pad,groups=x.shape[1]) - mu_x2
        sig_y2 = F.conv2d(y*y,w,padding=pad,groups=y.shape[1]) - mu_y2
        sig_xy = F.conv2d(x*y,w,padding=pad,groups=x.shape[1]) - mu_xy
        num = (2*mu_xy+C1)*(2*sig_xy+C2)
        den = (mu_x2+mu_y2+C1)*(sig_x2+sig_y2+C2)
        return (num/(den+1e-12)).mean().item()
    w = _gauss(11, 1.5, x.device)
    return _ssim_map(x,y,w)

def psnr(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    mse = np.mean((a-b)**2)
    return 99. if mse==0 else 20.0*math.log10(255.0/math.sqrt(mse))

def seamcarve_reduce_height(arr, model, device, target_h, ga_cfg):
    from PIL import Image
    from torchvision import transforms
    tfm = transforms.ToTensor()
    H,W = arr.shape[:2]
    while H > target_h:
        im = Image.fromarray(arr)
        with torch.no_grad():
            E = model(tfm(im).unsqueeze(0).to(device)).squeeze().cpu().numpy()
        centers, M = extract_keypoints_from_energy(E, nms_radius=3, clusters=200, window_size=9)
        seam = optimize_horizontal(E, pop=ga_cfg['pop_size'], gens=ga_cfg['generations'],
                                   pc=ga_cfg['pc'], pm=ga_cfg['pm'], k=ga_cfg['tournament_k'],
                                   window_mask=M, centers=centers, K_penalty=5.0, gamma_dist=0.1)
        arr = remove_horizontal_seam(arr, seam)
        H -= 1
    return arr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--data_root', default=None, help='Override data root (optional)')
    ap.add_argument('--target_h', type=int, default=None, help='Final height; if None uses 0.9 * H')
    ap.add_argument('--csv', default='results.csv')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, device = build_model(cfg['model']['base_ch'], device); model.eval()

    ga_cfg = cfg['ga']

    # Collect images from data root
    data_cfg = cfg['data']
    root = args.data_root or data_cfg['root']
    img_dir = os.path.join(root, "images")
    exts = (".png",".jpg",".jpeg",".bmp",".tif",".tiff",".ppm")
    paths = [os.path.join(img_dir,f) for f in os.listdir(img_dir) if f.lower().endswith(exts)]
    paths.sort()

    rows = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        arr = np.array(im)
        H,W = arr.shape[:2]
        target_h = args.target_h or int(0.9*H)

        # Our method
        out_sc = seamcarve_reduce_height(arr.copy(), model, device, target_h, ga_cfg)

        # Baseline (bicubic resize to same size)
        out_base = np.array(im.resize((W, target_h), resample=Image.BICUBIC))

        # Metrics vs baseline (same size)
        ssim_val = ssim(out_sc, out_base)
        psnr_val = psnr(out_sc, out_base)
        rows.append([os.path.basename(p), H, target_h, ssim_val, psnr_val])

    with open(args.csv, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(["image","H","target_h","SSIM_vsBicubic","PSNR_vsBicubic"])
        wr.writerows(rows)
    print(f"Wrote {args.csv} with {len(rows)} rows.")

if __name__ == '__main__':
    main()
