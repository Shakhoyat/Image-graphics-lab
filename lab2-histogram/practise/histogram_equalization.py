import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

img = cv2.imread("0853_gray.png", cv2.IMREAD_GRAYSCALE)
rows, cols = img.shape
total_pixels = rows * cols

# --- histogram / PDF / CDF of the input image ---
hist = np.zeros(256, dtype=int)
for pixel in img.flatten():
    hist[pixel] += 1

pdf = np.zeros(256, dtype=float)
for i in range(256):
    pdf[i] = hist[i] / total_pixels

cdf = np.zeros(256, dtype=float)
cdf[0] = pdf[0]
for i in range(1, 256):
    cdf[i] = cdf[i - 1] + pdf[i]

# --- equalization: transformation function s_k = round(255 * CDF(r_k)) ---
mapping = np.zeros(256, dtype=np.uint8)
for i in range(256):
    mapping[i] = round(255 * cdf[i])

equalized = np.zeros_like(img)
for i in range(rows):
    for j in range(cols):
        equalized[i, j] = mapping[img[i, j]]

# --- histogram / PDF / CDF of the equalized image ---
eq_hist = np.zeros(256, dtype=int)
for pixel in equalized.flatten():
    eq_hist[pixel] += 1

eq_pdf = np.zeros(256, dtype=float)
for i in range(256):
    eq_pdf[i] = eq_hist[i] / total_pixels

eq_cdf = np.zeros(256, dtype=float)
eq_cdf[0] = eq_pdf[0]
for i in range(1, 256):
    eq_cdf[i] = eq_cdf[i - 1] + eq_pdf[i]

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(20, 8))

plt.subplot(2, 4, 1); plt.imshow(img, cmap="gray"); plt.title("Original Image"); plt.axis("off")
plt.subplot(2, 4, 2); plt.bar(range(256), hist, width=1); plt.title("Original Histogram"); plt.xlim(0, 255)
plt.subplot(2, 4, 3); plt.plot(pdf); plt.title("Original PDF"); plt.xlim(0, 255)
plt.subplot(2, 4, 4); plt.plot(cdf); plt.title("Original CDF"); plt.xlim(0, 255)

plt.subplot(2, 4, 5); plt.imshow(equalized, cmap="gray"); plt.title("Equalized Image"); plt.axis("off")
plt.subplot(2, 4, 6); plt.bar(range(256), eq_hist, width=1); plt.title("Equalized Histogram"); plt.xlim(0, 255)
plt.subplot(2, 4, 7); plt.plot(eq_pdf); plt.title("Equalized PDF"); plt.xlim(0, 255)
plt.subplot(2, 4, 8); plt.plot(eq_cdf); plt.title("Equalized CDF"); plt.xlim(0, 255)

plt.tight_layout()
plt.savefig("outputs/histogram_equalization.png", dpi=150, bbox_inches="tight")
plt.show()
