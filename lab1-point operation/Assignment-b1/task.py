import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_PATH = "homework_a1_b1.png"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def convolve(image, kernel, padding="replicate"):
    """2D convolution without flipping the kernel: reverse the neighborhood indexing instead."""
    img = image.astype(np.float64)
    kh, kw = kernel.shape
    py, px = kh // 2, kw // 2

    mode = "edge" if padding == "replicate" else "constant"
    padded = np.pad(img, ((py, py), (px, px)), mode=mode)

    rows, cols = img.shape
    out = np.zeros_like(img)

    for x in range(rows):
        for y in range(cols):
            total = 0.0
            for i in range(kh):
                for j in range(kw):
                    total += kernel[i, j] * padded[x + kh - 1 - i, y + kw - 1 - j]
            out[x, y] = total

    return out


def gaussian_dx_kernel(size, sigma_x, sigma_y):
    """Approximate integer-valued 2D first-derivative-of-Gaussian kernel (d/dx)."""
    half = size // 2
    x, y = np.meshgrid(np.arange(-half, half + 1), np.arange(-half, half + 1))
    g = np.exp(-(x ** 2 / (2 * sigma_x ** 2) + y ** 2 / (2 * sigma_y ** 2)))
    dx = -(x / sigma_x ** 2) * g
    scale = np.abs(dx[dx != 0]).min()                 # smallest nonzero magnitude -> 1
    return np.round(dx / scale).astype(int)


original = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

kernel = gaussian_dx_kernel(size=5, sigma_x=1.0, sigma_y=1.0)
edges = convolve(original, kernel)                     # signed gradient response, no sum-normalization (sums to ~0)
convolved = ((edges - edges.min()) / (edges.max() - edges.min()) * 255).astype(np.uint8)

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(original, cmap="gray"); ax[0].set_xlabel("Fig 1: Original Image")
ax[1].imshow(kernel, cmap="viridis"); ax[1].set_xlabel("Fig 2: Derivative of Gaussian Kernel")
ax[2].imshow(convolved, cmap="gray"); ax[2].set_xlabel("Fig 3: Convolved Image")
for a in ax:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "result.png"), dpi=200, bbox_inches="tight")
plt.show()
