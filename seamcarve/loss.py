import torch
import torch.nn.functional as F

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
    return num/(den+1e-12)

def ssim_loss(x,y,win=11,sigma=1.5):
    w=_gauss(win,sigma,x.device); return 1.0 - _ssim_map(x,y,w).mean()

def energy_loss(pred, target, lambda_l1=1.0, lambda_ssim=1.0):
    """
    Weighted L1 + SSIM loss to preserve structure.
    `target` is a proxy map (e.g., gradient magnitude or saliency); replace with GT if available.
    """
    return lambda_l1*F.l1_loss(pred,target) + lambda_ssim*ssim_loss(pred,target)
