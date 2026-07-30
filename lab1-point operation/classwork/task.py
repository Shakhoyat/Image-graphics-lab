import os

import cv2
import matplotlib.pyplot as plt

IMAGE_PATH = "homework_a1_b1.png"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

x = cv2.Sobel(image, cv2.CV_32F, 1, 0, None, 3)
y = cv2.Sobel(image, cv2.CV_32F, 0, 1, None, 3)
magnitude = cv2.magnitude(x, y)

# normalize each to 0-255 for display / saving
x_img = cv2.normalize(x, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
y_img = cv2.normalize(y, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
mag_img = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

cv2.imwrite(os.path.join(OUTPUT_DIR, "sobel_x.png"), x_img)
cv2.imwrite(os.path.join(OUTPUT_DIR, "sobel_y.png"), y_img)
cv2.imwrite(os.path.join(OUTPUT_DIR, "magnitude.png"), mag_img)

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, img, caption in zip(ax, [x_img, y_img, mag_img], ["Fig 1: Sobel X", "Fig 2: Sobel Y", "Fig 3: Magnitude"]):
    a.imshow(img, cmap="gray")
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel(caption)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "result.png"), dpi=200, bbox_inches="tight")
plt.show()
