import numpy as np
from seamcarve.ops import remove_horizontal_seam

def test_remove_horizontal():
    img = np.zeros((10, 8, 3), dtype=np.uint8)
    seam = np.zeros(8, dtype=np.int32)
    out = remove_horizontal_seam(img, seam)
    assert out.shape == (9, 8, 3)
