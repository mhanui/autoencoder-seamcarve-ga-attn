
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SpatialAttention(nn.Module):
    """CBAM-style spatial attention."""
    def __init__(self, k=7):
        super().__init__()
        p = k // 2
        self.conv = nn.Conv2d(2, 1, k, padding=p, bias=False)
    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn

class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel attention."""
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 4)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c, h, 1), nn.ReLU(inplace=True),
            nn.Conv2d(h, c, 1), nn.Sigmoid()
        )
    def forward(self, x):
        w = self.fc(self.avg(x))
        return x * w

class DirectionalAttention(nn.Module):
    """Edge/gradient magnitude driven attention (Sobel)."""
    def __init__(self, c):
        super().__init__()
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)
        self.fuse = nn.Conv2d(c, c, 1)
    def forward(self, x):
        B, C, H, W = x.shape
        kx = self.kx.repeat(C,1,1,1)
        ky = self.ky.repeat(C,1,1,1)
        gx = F.conv2d(x, kx, padding=1, groups=C)
        gy = F.conv2d(x, ky, padding=1, groups=C)
        g = torch.sqrt(gx*gx + gy*gy + 1e-6)
        a = torch.sigmoid(self.fuse(g))
        return x * a

class TripleAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.s = SpatialAttention()
        self.c = ChannelAttention(c)
        self.d = DirectionalAttention(c)
    def forward(self, x):
        return self.d(self.c(self.s(x)))

class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(0.1, inplace=True),
        )
    def forward(self, x): return self.conv(x)

class UpBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = ConvBlock(i, o)
    def forward(self, x, skip):
        x = self.up(x)
        # simple gate on skip
        g = torch.sigmoid(torch.mean(skip, dim=1, keepdim=True))
        x = torch.cat([x, skip * g], dim=1)
        return self.conv(x)

class MultiScaleFuse(nn.Module):
    """Multi-scale processing: down/up sample branches + 1x1 fusion."""
    def __init__(self, c, scales=(0.5, 1.0, 2.0)):
        super().__init__()
        self.scales = scales
        self.fuse = nn.Conv2d(int(c*len(scales)), c, 1)
    def forward(self, x):
        B,C,H,W = x.shape
        xs = []
        for s in self.scales:
            if s == 1.0:
                xs.append(x)
            else:
                Hs = max(1, int(round(H*s))); Ws = max(1, int(round(W*s)))
                z = F.interpolate(x, size=(Hs,Ws), mode='bilinear', align_corners=False)
                z = F.interpolate(z, size=(H,W), mode='bilinear', align_corners=False)
                xs.append(z)
        y = torch.cat(xs, dim=1)
        return self.fuse(y)

class DirectionalBank(nn.Module):
    """K-direction responses via projecting Sobel gradients onto angles (approx directional conv)."""
    def __init__(self, c, K=8):
        super().__init__()
        self.K = K
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).view(1,1,3,3)
        ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)
        self.reduce = nn.Conv2d(c*K, c, 1)
    def forward(self, x):
        B,C,H,W = x.shape
        kx = self.kx.repeat(C,1,1,1)
        ky = self.ky.repeat(C,1,1,1)
        gx = F.conv2d(x, kx, padding=1, groups=C)
        gy = F.conv2d(x, ky, padding=1, groups=C)
        outs = []
        for k in range(self.K):
            theta = (torch.pi * 2.0 * k) / self.K
            theta = torch.as_tensor(theta, device=x.device)
            ct = torch.cos(theta); st = torch.sin(theta)
            resp = gx*ct + gy*st
            outs.append(resp)
        y = torch.cat(outs, dim=1)
        return self.reduce(y)

class FeatureFusion(nn.Module):
    """Fuse multi-level encoder/decoder maps with learnable weights and specialized convs."""
    def __init__(self, c, enc_cs):
        super().__init__()
        self.enc_proj = nn.ModuleList([nn.Conv2d(ci, c, 1) for ci in enc_cs])
        self.alpha = nn.Parameter(torch.ones(5, dtype=torch.float32))
        self.edge_head = nn.Conv2d(c, c, 3, padding=1)
        self.shape_head = DirectionalBank(c, K=8)
        self.connect_head = nn.Conv2d(c, c, 3, padding=1)
        self.out = nn.Conv2d(3*c, c, 1)
    def forward(self, e_maps, d1):
        B,C,H,W = d1.shape
        ups = []
        for i, em in enumerate(e_maps):
            emu = F.interpolate(em, size=(H,W), mode='bilinear', align_corners=False)
            emu = self.enc_proj[i](emu)
            ups.append(emu)
        stacks = torch.stack([*ups, d1], dim=0)  # (5,B,C,H,W)
        w = torch.softmax(self.alpha, dim=0).view(5,1,1,1,1)
        fused = (w * stacks).sum(dim=0)  # (B,C,H,W)
        edge = self.edge_head(fused)
        shape = self.shape_head(fused)
        conn = self.connect_head(fused)
        y = torch.cat([edge, shape, conn], dim=1)
        return self.out(y)

class EnergyNet(nn.Module):
    """U-Net backbone + TripleAttention bottleneck + MultiScale + FeatureFusion → sigmoid(energy)."""
    def __init__(self, base_ch=32):
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*16
        self.enc1 = ConvBlock(3, c1); self.pool = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)
        self.bottleneck = nn.Sequential(ConvBlock(c4, c5), TripleAttention(c5))
        self.multiscale = MultiScaleFuse(c5)
        # Decoder expects concatenation with skip, so input channels are sum
        self.dec4 = UpBlock(c5 + c4, c4)
        self.dec3 = UpBlock(c4 + c3, c3)
        self.dec2 = UpBlock(c3 + c2, c2)
        self.dec1 = UpBlock(c2 + c1, c1)
        self.fuse = FeatureFusion(c1, enc_cs=(c1,c2,c3,c4))
        self.out_conv = nn.Conv2d(c1, 1, 1)
    def forward(self, x):
        e1 = self.enc1(x); p1 = self.pool(e1)
        e2 = self.enc2(p1); p2 = self.pool(e2)
        e3 = self.enc3(p2); p3 = self.pool(e3)
        e4 = self.enc4(p3); p4 = self.pool(e4)
        b = self.bottleneck(p4)
        b = self.multiscale(b)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        fused = self.fuse([e1,e2,e3,e4], d1)
        return torch.sigmoid(self.out_conv(fused))

def build_model(base_ch=32, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = EnergyNet(base_ch=base_ch).to(device)
    return net, device
