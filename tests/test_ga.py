import numpy as np
from seamcarve.ga import optimize_horizontal

def test_ga_adjacency():
    E = np.random.rand(64, 96).astype(np.float32)
    seam = optimize_horizontal(E, pop=10, gens=5)
    diffs = np.abs(np.diff(seam))
    assert (diffs <= 1).all()
