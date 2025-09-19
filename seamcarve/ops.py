import numpy as np
from PIL import Image

def remove_horizontal_seam(img_np, seam_y):
    """Remove a horizontal seam `seam_y` (len=W)."""
    H,W = img_np.shape[:2]
    out = np.zeros((H-1, W, img_np.shape[2]), dtype=img_np.dtype)
    for x in range(W):
        y = seam_y[x]
        out[:, x, :] = np.delete(img_np[:, x, :], y, axis=0)
    return out

def remove_vertical_seam(img_np, seam_x):
    """Remove a vertical seam `seam_x` (len=H)."""
    H,W = img_np.shape[:2]
    out = np.zeros((H, W-1, img_np.shape[2]), dtype=img_np.dtype)
    for y in range(H):
        x = seam_x[y]
        out[y, :, :] = np.delete(img_np[y, :, :], x, axis=0)
    return out

def draw_seam_on_image(pil_image, seam_y, color=(255,0,0)):
    """Overlay a horizontal seam on an image for visualization."""
    arr = np.array(pil_image).copy()
    H,W = arr.shape[:2]
    for x in range(W):
        y = int(np.clip(seam_y[x], 0, H-1))
        arr[y, x, :] = np.array(color, dtype=np.uint8)
    return Image.fromarray(arr)
