import torch
from seamcarve.model import EnergyNet

def test_forward_shape():
    net = EnergyNet(base_ch=16)
    x = torch.randn(2,3,128,128)
    y = net(x)
    assert y.shape == (2,1,128,128)
    assert (y.min() >= 0) and (y.max() <= 1)
