import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

pdf_x = np.load("0853_pdf.npy")                                # given PDF(X)
y = cv2.imread("0853_gray_output.png", cv2.IMREAD_GRAYSCALE)   # given equalized image Y
rows, cols = y.shape
total_pixels = rows * cols

# CDF of the given PDF(X)
cdf_x = np.zeros(256, dtype=float)
cdf_x[0] = pdf_x[0]
for i in range(1, 256):
    cdf_x[i] = cdf_x[i - 1] + pdf_x[i]

# equalization maps x -> round(255 * CDF_X(x)), so CDF_X(x) ~= s / 255.
# invert: for every output level s, find the smallest x whose CDF_X already reaches s/255
inverse = np.zeros(256, dtype=np.uint8)
for s in range(256):
    x = 0
    while x < 255 and cdf_x[x] < s / 255:
        x += 1
    inverse[s] = x

reconstructed = np.zeros_like(y)
for i in range(rows):
    for j in range(cols):
        reconstructed[i, j] = inverse[y[i, j]]

# --- histogram / PDF / CDF of the reconstructed image ---
rec_hist = np.zeros(256, dtype=int)
for pixel in reconstructed.flatten():
    rec_hist[pixel] += 1
rec_pdf = rec_hist / total_pixels
rec_cdf = np.zeros(256, dtype=float)
rec_cdf[0] = rec_pdf[0]
for i in range(1, 256):
    rec_cdf[i] = rec_cdf[i - 1] + rec_pdf[i]

# --- histogram / PDF / CDF of the given output image Y ---
y_hist = np.zeros(256, dtype=int)
for pixel in y.flatten():
    y_hist[pixel] += 1
y_pdf = y_hist / total_pixels
y_cdf = np.zeros(256, dtype=float)
y_cdf[0] = y_pdf[0]
for i in range(1, 256):
    y_cdf[i] = y_cdf[i - 1] + y_pdf[i]

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1); plt.imshow(reconstructed, cmap="gray"); plt.title("Reconstructed Image"); plt.axis("off")
plt.subplot(2, 3, 2); plt.plot(pdf_x, label="Given"); plt.plot(rec_pdf, label="Reconstructed"); plt.title("PDF"); plt.legend()
plt.subplot(2, 3, 3); plt.plot(cdf_x, label="Given"); plt.plot(rec_cdf, label="Reconstructed"); plt.title("CDF"); plt.legend()

plt.subplot(2, 3, 4); plt.imshow(y, cmap="gray"); plt.title("Output Image (Y)"); plt.axis("off")
plt.subplot(2, 3, 5); plt.plot(y_pdf, color="r"); plt.title("PDF of Output")
plt.subplot(2, 3, 6); plt.plot(y_cdf, color="r"); plt.title("CDF of Output")

plt.tight_layout()
plt.savefig("outputs/cw_reconstruction.png", dpi=150, bbox_inches="tight")
plt.show()
