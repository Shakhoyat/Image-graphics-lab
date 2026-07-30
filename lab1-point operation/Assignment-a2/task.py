import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_PATH = "homework_a2_b2.png"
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


original = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])  # f -> laplacian = f * kernel
laplacian = convolve(original, laplacian_kernel)                  # step 1: second-derivative edge response
sharpened = np.clip(original - laplacian, 0, 255).astype(np.uint8)  # step 2: subtract (center coeff is negative)

fig, ax = plt.subplots(1, 2, figsize=(8, 4))
for a, img, caption in zip(ax, [original, sharpened], ["Fig 1: Original Image", "Fig 2: Laplacian Sharpening"]):
    a.imshow(img, cmap="gray")
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel(caption)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "result.png"), dpi=200, bbox_inches="tight")
plt.show()
