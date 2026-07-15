"""
CSE 4102: Computer Graphics and Image Processing Laboratory
Lab 01 : Point & Spatial Processing
--------------------------------------------------------------
এই স্ক্রিপ্টে Lab 01-এর প্রতিটি কনসেপ্ট (Negative, Log, Gamma,
Thresholding, Box Blur, Gaussian Blur, Sharpen, Laplacian Edge
Detection, Sobel + Magnitude, Laplacian Sharpening, Unsharp Masking)
এর সম্পূর্ণ কোড আছে।

ব্যবহার:
    1. নিচের IMAGE_PATH ভ্যারিয়েবলে নিজের ছবির path বসাও।
    2. রান করলে outputs/ ফোল্ডারে সব রেজাল্ট সেভ হবে + একটা
       গ্রিড দেখাবে (matplotlib)।
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==================================================================
# 0. Setup
# ==================================================================
IMAGE_PATH = "input.jpg"          # <-- তোমার ছবির path এখানে দাও
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
if image is None:
    raise FileNotFoundError(f"Could not read image at '{IMAGE_PATH}'")

height, width = image.shape
print(f"Image loaded: {width}x{height}, min={image.min()}, max={image.max()}")


def save(name, img):
    """Helper: clip to [0,255], convert to uint8, and save/show-ready."""
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUTPUT_DIR, name), img)
    return img


# ==================================================================
# 1. POINT PROCESSING  (পিক্সেল-ভিত্তিক অপারেশন)
# ------------------------------------------------------------------
# সংজ্ঞা: আউটপুট পিক্সেল s শুধুমাত্র corresponding input পিক্সেল r-এর
# উপর নির্ভর করে, s = T(r)। প্রতিবেশী (neighbour) পিক্সেলের কোনো
# ভূমিকা নেই।
# ==================================================================

# ------------------------------------------------------------------
# 1.1 Negative Transformation
#     গাণিতিক রূপ:  s = 255 - r
#     ব্যাখ্যা: উজ্জ্বল (bright) অংশ অন্ধকার হয়ে যায়, আর অন্ধকার অংশ
#     উজ্জ্বল হয়ে যায় — অনেকটা ফটোগ্রাফিক ফিল্ম নেগেটিভের মতো।
#     মেডিকেল ইমেজিং-এ (X-ray) সূক্ষ্ম সাদা/হালকা-ধূসর অংশ স্পষ্ট
#     করতে ব্যবহার হয়।
# ------------------------------------------------------------------
negative = 255 - image
save("1_negative.png", negative)

# ------------------------------------------------------------------
# 1.2 Log Transformation
#     গাণিতিক রূপ:  s = c * log(1 + r)
#     এখানে c = 255 / log(1 + 255)  →  আউটপুট 0-255 রেঞ্জে থাকার জন্য
#     normalizing constant।
#     ব্যাখ্যা: log ফাংশন নিচের (low intensity/dark) মানগুলোকে
#     stretch করে আর উঁচু (high intensity/bright) মানগুলোকে compress
#     করে। ফলে dark region-এর ডিটেইল স্পষ্ট হয় — dynamic range
#     compression-এর জন্য খুবই কার্যকর (যেমন Fourier spectrum
#     visualize করার সময়)।
# ------------------------------------------------------------------
c_log = 255.0 / np.log(1 + 255.0)
log_image = c_log * np.log(1 + image.astype(np.float32))
save("2_log.png", log_image)

# ------------------------------------------------------------------
# 1.3 Gamma (Power-Law) Transformation
#     গাণিতিক রূপ:  s = c * r^gamma      (r স্বাভাবিকীকৃত থাকে [0,1] এ)
#     ব্যাখ্যা:
#       - gamma < 1  →  dark region উজ্জ্বল হয় (curve উপরে ওঠে,
#         স্লাইডের লাল কার্ভ, gamma=0.4)
#       - gamma = 1  →  কোনো পরিবর্তন হয় না (identity, সবুজ কার্ভ)
#       - gamma > 1  →  bright region অন্ধকার হয় (curve নিচে নামে,
#         স্লাইডের বেগুনি কার্ভ, gamma=2.5)
#     মনিটর/ক্যামেরা ক্যালিব্রেশন (gamma correction) এবং কন্ট্রাস্ট
#     অ্যাডজাস্টমেন্টে ব্যবহৃত হয়।
# ------------------------------------------------------------------
gamma = 2.5
c_gamma = 1.0
normalized = image.astype(np.float32) / 255.0
gamma_image = 255.0 * c_gamma * (normalized ** gamma)
save(f"3_gamma_{gamma}.png", gamma_image)

# ------------------------------------------------------------------
# 1.4 Image Thresholding
#     গাণিতিক রূপ:
#         s = 255   যদি r >= T (threshold)
#         s = 0     অন্যথায়
#     ব্যাখ্যা: এটি একটি binary (segmentation-এর মতো) অপারেশন —
#     ছবিকে সাদা-কালো দুই ভাগে ভাগ করে। ROI (region of interest)
#     আলাদা করতে বা background থেকে object আলাদা করতে ব্যবহার হয়।
# ------------------------------------------------------------------
T = 150
threshold_image = np.where(image >= T, 255, 0)
save("4_threshold.png", threshold_image)


# ==================================================================
# 2. SPATIAL FILTERING / CONVOLUTION (প্রতিবেশী-ভিত্তিক অপারেশন)
# ------------------------------------------------------------------
# সংজ্ঞা: আউটপুট পিক্সেল corresponding input পিক্সেল + তার
# প্রতিবেশী (neighbourhood) পিক্সেলগুলোর উপর নির্ভর করে।
#
# 2D discrete convolution:
#     (w ⋆ f)(x, y) = Σ_{s=-a}^{a} Σ_{t=-b}^{b} w(s,t) * f(x-s, y-t)
#
# যেখানে kernel সাইজ m×n = (2a+1)×(2b+1)।  Convolution-এর সময়
# kernel-টি 180° ঘুরিয়ে (flip) নিয়ে তারপর sliding window
# element-wise multiply + sum করা হয়।  (Correlation-এ flip করা হয়
# না — cv2.filter2D আসলে correlation করে, তাই symmetric kernel
# হলে দুটোই একই ফলাফল দেয়।)
# ==================================================================

# ------------------------------------------------------------------
# 2.1 Box Blur (Mean/Average Filter)
#     kernel: সব মান 1, এবং শেষে kernel-এর সব মানের যোগফল দিয়ে ভাগ
#     (normalize) করা হয় → গড় মান বের হয়।
#     ব্যাখ্যা: প্রতিটি পিক্সেলকে তার আশেপাশের পিক্সেলগুলোর average
#     দিয়ে replace করা হয় — ফলে ছবি smooth/blur হয়, noise কমে,
#     কিন্তু edge-ও কিছুটা নরম হয়ে যায়।
# ------------------------------------------------------------------
box_blur = cv2.blur(image, (5, 5))
save("5_box_blur.png", box_blur)

# ------------------------------------------------------------------
# 2.2 Gaussian Blur
#     kernel মান আসে 2D Gaussian ফাংশন থেকে:
#         G(x,y) = (1 / 2πσ²) * exp( -(x²+y²) / 2σ² )
#     ব্যাখ্যা: কেন্দ্রের পিক্সেলকে সবচেয়ে বেশি ওজন (weight) এবং
#     দূরের পিক্সেলকে কম ওজন দেওয়া হয় — box blur-এর চেয়ে বেশি
#     স্বাভাবিক (natural) এবং কম artifact-যুক্ত blur পাওয়া যায়।
#     σ (sigma) বাড়ালে blur বেশি হয়।
# ------------------------------------------------------------------
gaussian_blur = cv2.GaussianBlur(image, (5, 5), 1)
save("6_gaussian_blur.png", gaussian_blur)

# ------------------------------------------------------------------
# 2.3 Sharpening
#     kernel:  [[0,-1,0],
#               [-1,5,-1],
#               [0,-1,0]]
#     ব্যাখ্যা: এটি মূলত  original + (original - blurred neighbours)
#     ধরনের একটা অপারেশন। কেন্দ্রের পিক্সেলের গুরুত্ব বাড়িয়ে আর
#     চারপাশের পিক্সেল বিয়োগ করে edge/detail গুলো আরও প্রকট
#     (enhanced) করা হয়।
# ------------------------------------------------------------------
sharpen_kernel = np.array([[0, -1, 0],
                            [-1, 5, -1],
                            [0, -1, 0]], dtype=np.float32)
sharpened = cv2.filter2D(image, cv2.CV_32F, sharpen_kernel)
save("7_sharpen.png", sharpened)

# ------------------------------------------------------------------
# 2.4 Edge Detection — 4-Neighbour Laplacian
#     kernel:  [[0,-1,0],
#               [-1,4,-1],
#               [0,-1,0]]
#     গাণিতিক ভিত্তি — Laplacian হলো দ্বিতীয় ডেরিভেটিভ (second
#     derivative) অপারেটর:
#         ∇²f = ∂²f/∂x² + ∂²f/∂y²
#     ডিসক্রিট আকারে: ∇²f(x,y) ≈ f(x+1,y)+f(x-1,y)+f(x,y+1)+f(x,y-1) − 4f(x,y)
#     উপরের kernel-টি হলো  −∇²f  (sign উল্টানো), তাই আউটপুটে
#     পিক্সেল intensity যেখানে হঠাৎ পরিবর্তন হয় (edge) সেখানে বড়
#     মান (bright) দেখা যায়, আর সমতল (flat) অঞ্চলে মান শূন্যের
#     কাছাকাছি (dark) থাকে।
# ------------------------------------------------------------------
laplacian_kernel = np.array([[0, -1, 0],
                              [-1, 4, -1],
                              [0, -1, 0]], dtype=np.float32)
laplacian = cv2.filter2D(image, cv2.CV_32F, laplacian_kernel)
save("8_laplacian_edge.png", laplacian)


# ==================================================================
# 3. CLASS WORK — Sobel Filter (x, y) + Gradient Magnitude
# ------------------------------------------------------------------
#   Sobel kernel গুলো first derivative (gradient) approximate করে:
#       Gx = [[-1, 0, 1],
#             [-2, 0, 2],
#             [-1, 0, 1]]      →  x-দিকের (উলম্ব edge) পরিবর্তন ধরে
#
#       Gy = [[-1,-2,-1],
#             [ 0, 0, 0],
#             [ 1, 2, 1]]      →  y-দিকের (আনুভূমিক edge) পরিবর্তন ধরে
#
#   Gradient magnitude:
#       |∇f| = sqrt(Gx² + Gy²)
#   এটাই আসল edge strength নির্দেশ করে (দিক-নিরপেক্ষভাবে, যেকোনো
#   দিকের edge-ই ধরা পড়ে)।
# ==================================================================
sobel_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, None, 3)   # x-direction gradient
sobel_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, None, 3)   # y-direction gradient
magnitude = cv2.magnitude(sobel_x, sobel_y)             # sqrt(Gx^2 + Gy^2)

save("9_sobel_x.png", sobel_x)
save("10_sobel_y.png", sobel_y)
save("11_sobel_magnitude.png", magnitude)


# ==================================================================
# 4. HOME WORK — Laplacian Sharpening & Unsharp Masking
# ==================================================================

# ------------------------------------------------------------------
# 4.1 Laplacian Sharpening
#     গাণিতিক রূপ:  g(x,y) = f(x,y) + (−∇²f(x,y))
#     (উপরের laplacian_kernel আসলে −∇²f বের করে, তাই সরাসরি যোগ
#     করলেই sharpening হয়ে যায়; সাধারণ ∇²f ব্যবহার করলে বিয়োগ করতে হতো)
#     ব্যাখ্যা: original ছবির সাথে তার second-derivative (edge
#     information) যোগ করে দিলে edge/detail গুলো বেশি প্রকট হয়ে
#     ওঠে, কিন্তু flat region প্রায় অপরিবর্তিত থাকে।
# ------------------------------------------------------------------
lap_for_sharpen = cv2.filter2D(image, cv2.CV_32F, laplacian_kernel)
laplacian_sharpened = image.astype(np.float32) + lap_for_sharpen
save("12_laplacian_sharpening.png", laplacian_sharpened)

# ------------------------------------------------------------------
# 4.2 Unsharp Masking
#     ধাপ:
#         1) blurred = Gaussian_Blur(f)
#         2) mask = f − blurred                     (high-frequency detail)
#         3) g = f + k * mask                        (k = amount, সাধারণত 0.5–2)
#     গাণিতিক রূপ:
#         g(x,y) = f(x,y) + k * [ f(x,y) − f̄(x,y) ]
#     ব্যাখ্যা: প্রথমে ছবি ব্লার করে একটা "নরম" ভার্সন বানানো হয়,
#     তারপর original থেকে সেই blurred ভার্সন বিয়োগ করলে শুধু
#     high-frequency detail (edge/texture) অংশটা বেরিয়ে আসে (mask)।
#     সেই mask-কে k গুণ করে original-এর সাথে আবার যোগ করলে ছবি
#     শার্প হয়ে যায় — এটাই পুরনো ফটোগ্রাফিক ডার্করুম টেকনিক থেকে
#     অনুপ্রাণিত পদ্ধতি।
# ------------------------------------------------------------------
blurred_for_unsharp = cv2.GaussianBlur(image, (5, 5), 1).astype(np.float32)
mask = image.astype(np.float32) - blurred_for_unsharp
k = 1.5  # sharpening amount
unsharp = image.astype(np.float32) + k * mask
save("13_unsharp_masking.png", unsharp)


# ==================================================================
# 5. Display everything in a grid
# ==================================================================
results = [
    ("Original", image),
    ("Negative", negative),
    ("Log", log_image),
    (f"Gamma ({gamma})", gamma_image),
    ("Threshold", threshold_image),
    ("Box Blur", box_blur),
    ("Gaussian Blur", gaussian_blur),
    ("Sharpen", sharpened),
    ("Laplacian Edge", laplacian),
    ("Sobel X", sobel_x),
    ("Sobel Y", sobel_y),
    ("Sobel Magnitude", magnitude),
    ("Laplacian Sharpening", laplacian_sharpened),
    ("Unsharp Masking", unsharp),
]

cols = 4
rows = int(np.ceil(len(results) / cols))
plt.figure(figsize=(4 * cols, 4 * rows))
for idx, (title, img) in enumerate(results, start=1):
    plt.subplot(rows, cols, idx)
    plt.imshow(np.clip(img, 0, 255).astype(np.uint8), cmap="gray")
    plt.title(title)
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "0_summary_grid.png"), dpi=150)
plt.show()

print(f"\nAll results saved in '{OUTPUT_DIR}/' folder.")