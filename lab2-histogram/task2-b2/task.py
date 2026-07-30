import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

pdf = np.load("boat_hsv_v_pdf.npy")                       # given: PDF of the original V channel
equalized_rgb = cv2.imread("equalized_image_hsv_v.png")   # given: RGB image with V channel equalized
h, s, v_eq = cv2.split(cv2.cvtColor(equalized_rgb, cv2.COLOR_BGR2HSV))
rows, cols = v_eq.shape
total_pixels = rows * cols

cdf = np.zeros(256, dtype=float)
cdf[0] = pdf[0]
for i in range(1, 256):
    cdf[i] = cdf[i - 1] + pdf[i]

# invert s_k = round(255 * CDF(r_k)): for every level t, find the smallest r whose CDF(r) reaches t/255
inverse = np.zeros(256, dtype=np.uint8)
for t in range(256):
    r = 0
    while r < 255 and cdf[r] < t / 255:
        r += 1
    inverse[t] = r
# mapping from equalized levels to original levels
v_rec = np.zeros_like(v_eq)
for i in range(rows):
    for j in range(cols):
        v_rec[i, j] = inverse[v_eq[i, j]]

reconstructed_rgb = cv2.cvtColor(cv2.merge([h, s, v_rec]), cv2.COLOR_HSV2BGR)
cv2.imwrite("reconstructed_image.png", reconstructed_rgb)


def pdf_cdf(channel):
    hist = np.zeros(256, dtype=int)
    for pixel in channel.flatten():
        hist[pixel] += 1
    p = hist / total_pixels
    c = np.zeros(256, dtype=float)
    c[0] = p[0]
    for i in range(1, 256):
        c[i] = c[i - 1] + p[i]
    return p, c


eq_pdf, eq_cdf = pdf_cdf(v_eq)
rec_pdf, rec_cdf = pdf_cdf(v_rec)

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(16, 8))

plt.subplot(2, 3, 1); plt.imshow(cv2.cvtColor(reconstructed_rgb, cv2.COLOR_BGR2RGB)); plt.title("Reconstructed Image"); plt.axis("off")
plt.subplot(2, 3, 2); plt.plot(pdf, label="Given"); plt.plot(rec_pdf, label="Reconstructed", alpha=0.7); plt.title("PDF: Given vs Reconstructed"); plt.legend(); plt.xlim(0, 255)
plt.subplot(2, 3, 3); plt.plot(cdf, label="Given"); plt.plot(rec_cdf, label="Reconstructed", alpha=0.7); plt.title("CDF: Given vs Reconstructed"); plt.legend(); plt.xlim(0, 255)

plt.subplot(2, 3, 4); plt.imshow(cv2.cvtColor(equalized_rgb, cv2.COLOR_BGR2RGB)); plt.title("Equalized Image"); plt.axis("off")
plt.subplot(2, 3, 5); plt.plot(eq_pdf, color="r"); plt.title("PDF of Equalized Image"); plt.xlim(0, 255)
plt.subplot(2, 3, 6); plt.plot(eq_cdf, color="r"); plt.title("CDF of Equalized Image"); plt.xlim(0, 255)

plt.tight_layout()
plt.savefig("outputs/task.png", dpi=150, bbox_inches="tight")
plt.show()
