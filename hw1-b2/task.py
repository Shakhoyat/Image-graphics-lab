import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_PATH = "hw1-b2\homework_a2_b2.png"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def convolve(image, kernel, padding="replicate"):
    """2D convolution: flip the kernel, then slide-and-sum over the image."""
    img = image.astype(np.float64)
    ker = kernel[::-1, ::-1]  # flip
    kh, kw = ker.shape
    py, px = kh // 2, kw // 2
    padded = np.pad(img, ((py, py), (px, px)), mode="edge" if padding == "replicate" else "constant")
    out = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            out += ker[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return out

def gaussian_kernel(size, sigma):
    """Normalized size x size 2D Gaussian kernel."""
    half = size // 2
    x, y = np.meshgrid(np.arange(-half, half + 1), np.arange(-half, half + 1))
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    return g / g.sum()

original = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
f = original.astype(np.float64)

kernel = gaussian_kernel(size=5, sigma=1.0)                      # f_blur = f * g → mask = f − f_blur → result = f + k × mask
f_blur = convolve(f, kernel)                                     # step 1: blur
mask = f - f_blur                                                # step 2: lost high-frequency detail
sharpened = np.clip(f + 1.0 * mask, 0, 255).astype(np.uint8)     # step 3: add detail back (k = 1)


fig, ax = plt.subplots(1, 2, figsize=(8, 4))
for a, img, caption in zip(ax, [original, sharpened], ["Fig 1: Original Image", "Fig 2: Unsharp Masking"]):
    a.imshow(img, cmap="gray")
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel(caption)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "result.png"), dpi=200, bbox_inches="tight")
plt.show()