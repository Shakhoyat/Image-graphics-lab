import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

img = cv2.imread("0853_gray.png", cv2.IMREAD_GRAYSCALE)  # original X
rows, cols = img.shape
total_pixels = rows * cols

# --- PDF / CDF of the original image (the "given" knowledge for reconstruction) ---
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

# --- forward: equalize X -> Y, s_k = round(255 * CDF(r_k)) ---
mapping = np.zeros(256, dtype=np.uint8)
for i in range(256):
    mapping[i] = round(255 * cdf[i])

equalized = np.zeros_like(img)
for i in range(rows):
    for j in range(cols):
        equalized[i, j] = mapping[img[i, j]]

# --- backward: reconstruct X_hat from Y using only the original CDF ---
# for every level s, find the smallest r whose CDF(r) already reaches s/255
inverse = np.zeros(256, dtype=np.uint8)
for s in range(256):
    r = 0
    while r < 255 and cdf[r] < s / 255:
        r += 1
    inverse[s] = r

reconstructed = np.zeros_like(img)
for i in range(rows):
    for j in range(cols):
        reconstructed[i, j] = inverse[equalized[i, j]]

# --- compare reconstructed image against the original ---
rec_hist = np.zeros(256, dtype=int)
for pixel in reconstructed.flatten():
    rec_hist[pixel] += 1

rec_pdf = np.zeros(256, dtype=float)
for i in range(256):
    rec_pdf[i] = rec_hist[i] / total_pixels

rec_cdf = np.zeros(256, dtype=float)
rec_cdf[0] = rec_pdf[0]
for i in range(1, 256):
    rec_cdf[i] = rec_cdf[i - 1] + rec_pdf[i]

diff = cv2.absdiff(img, reconstructed)
mae = diff.mean()
print(f"Mean absolute error, original vs reconstructed: {mae:.3f} gray levels")

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1); plt.imshow(img, cmap="gray"); plt.title("Original Image (X)"); plt.axis("off")
plt.subplot(2, 3, 2); plt.imshow(equalized, cmap="gray"); plt.title("Equalized Image (Y)"); plt.axis("off")
plt.subplot(2, 3, 3); plt.imshow(reconstructed, cmap="gray"); plt.title("Reconstructed Image (X-hat)"); plt.axis("off")

plt.subplot(2, 3, 4)
plt.plot(pdf, label="Original"); plt.plot(rec_pdf, label="Reconstructed", alpha=0.7)
plt.title("PDF: Original vs Reconstructed"); plt.legend(); plt.xlim(0, 255)

plt.subplot(2, 3, 5)
plt.plot(cdf, label="Original"); plt.plot(rec_cdf, label="Reconstructed", alpha=0.7)
plt.title("CDF: Original vs Reconstructed"); plt.legend(); plt.xlim(0, 255)

plt.subplot(2, 3, 6)
plt.imshow(diff, cmap="hot"); plt.title(f"Absolute Difference (MAE = {mae:.2f})"); plt.axis("off")

plt.tight_layout()
plt.savefig("outputs/histogram_reconstruction.png", dpi=150, bbox_inches="tight")
plt.show()
