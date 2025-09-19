
import numpy as np

def nms_2d(score, radius=3, threshold=0.2, max_points=10000):
    """Simple 2D non-maximum suppression on a heatmap.
    radius: neighborhood radius for local maxima (Chebyshev)
    threshold: minimum score to consider"""
    H, W = score.shape
    pad = radius
    padded = np.pad(score, pad, mode='constant', constant_values=0)
    pts = []
    for y in range(H):
        for x in range(W):
            v = score[y, x]
            if v < threshold:
                continue
            ys = slice(y, y + 2*radius + 1)
            xs = slice(x, x + 2*radius + 1)
            window = padded[ys.start:ys.stop, xs.start:xs.stop]
            if v >= window.max():
                pts.append((y, x, v))
    pts.sort(key=lambda t: t[2], reverse=True)
    if max_points:
        pts = pts[:max_points]
    if not pts:
        return np.zeros((0,2), dtype=np.int32)
    arr = np.array([(p[0], p[1]) for p in pts], dtype=np.int32)
    return arr

def kmeans(points, K, iters=20, seed=42):
    """Lightweight KMeans on integer 2D points.
    points: (N,2) as (y,x)
    returns centers as (K,2)"""
    if len(points) == 0:
        return np.zeros((0,2), dtype=np.int32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), size=min(K, len(points)), replace=False)
    centers = points[idx].astype(np.float32)
    for _ in range(iters):
        d2 = ((points[:,None,:] - centers[None,:,:])**2).sum(axis=2)
        lab = d2.argmin(axis=1)
        for k in range(centers.shape[0]):
            mask = (lab == k)
            if np.any(mask):
                centers[k] = points[mask].mean(axis=0)
    return centers.astype(np.int32)

def make_windows(centers, H, W, w):
    """Build boolean mask (H,W) True inside any w×w window centered at centers."""
    if len(centers)==0:
        return np.zeros((H,W), dtype=bool)
    half = w//2
    M = np.zeros((H,W), dtype=bool)
    for (cy, cx) in centers:
        y0 = max(int(cy)-half, 0); y1 = min(int(cy)+half+1, H)
        x0 = max(int(cx)-half, 0); x1 = min(int(cx)+half+1, W)
        M[y0:y1, x0:x1] = True
    return M

def extract_keypoints_from_energy(E, nms_radius=3, thr=None, max_points=5000, clusters=200, window_size=9):
    """From energy map E in [0,1], extract keypoints, cluster to K centers, and build window mask.
    Returns: centers (K,2), window_mask (H,W) bool."""
    H, W = E.shape
    if thr is None:
        thr = 0.5 * (E.mean() + E.max())
    pts = nms_2d(E, radius=nms_radius, threshold=thr, max_points=max_points)
    if len(pts) == 0:
        return np.zeros((0,2), dtype=np.int32), np.zeros((H,W), dtype=bool)
    K = min(clusters, len(pts))
    centers = kmeans(pts, K)
    M = make_windows(centers, H, W, window_size)
    return centers, M
