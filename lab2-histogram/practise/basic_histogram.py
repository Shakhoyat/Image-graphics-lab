import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

img = cv2.imread("0853_gray.png", cv2.IMREAD_GRAYSCALE)
rows, cols = img.shape
total_pixels = rows * cols

# Histogram: h(r_k) = n_k, count of pixels at each gray level
hist = np.zeros(256, dtype=int)
for pixel in img.flatten():
    hist[pixel] += 1

# PDF: p(r_k) = n_k / (rows * cols)
pdf = np.zeros(256, dtype=float)
for i in range(256):
    pdf[i] = hist[i] / total_pixels

# CDF: running sum of the PDF
cdf = np.zeros(256, dtype=float)
cdf[0] = pdf[0]
for i in range(1, 256):
    cdf[i] = cdf[i - 1] + pdf[i]

os.makedirs("outputs", exist_ok=True)
fig = plt.figure(figsize=(16, 4))

plt.subplot(1, 4, 1)
plt.imshow(img, cmap="gray"); plt.title("Image"); plt.axis("off")

plt.subplot(1, 4, 2)
plt.bar(range(256), hist, width=1, color="gray"); plt.title("Histogram  h(r) = n_k"); plt.xlim(0, 255)

plt.subplot(1, 4, 3)
plt.bar(range(256), pdf, width=1, color="steelblue"); plt.title("PDF  p(r) = n_k / MN"); plt.xlim(0, 255)

plt.subplot(1, 4, 4)
plt.plot(cdf, color="darkorange"); plt.title("CDF"); plt.xlim(0, 255)

plt.tight_layout()
plt.savefig("outputs/basic_histogram.png", dpi=150, bbox_inches="tight")
plt.show()
