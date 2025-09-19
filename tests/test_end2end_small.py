import numpy as np, torch
from PIL import Image
from seamcarve.model import build_model
from seamcarve.ga import optimize_horizontal
from seamcarve.ops import remove_horizontal_seam

def test_end2end_small():
    model, device = build_model(8)  # small model
    arr = (np.random.rand(64, 96, 3)*255).astype(np.uint8)
    E = model(torch.from_numpy(arr.transpose(2,0,1)).unsqueeze(0).float()/255.).sigmoid().squeeze().detach().cpu().numpy()
    seam = optimize_horizontal(E, pop=10, gens=5)
    out = remove_horizontal_seam(arr, seam)
    assert out.shape[0] == arr.shape[0]-1
