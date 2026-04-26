"""
Name: Shravan
Roll No: 2301010465
Course: Image Processing & Computer Vision
Assignment Title: Intelligent Image Enhancement & Analysis System
Date: 15-04-26
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import math
from skimage.metrics import structural_similarity as ssim

print("==============================================")
print(" Intelligent Image Processing System ")
print("==============================================")

# Create outputs folder
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# ---------------------------
# Task 2: Image Acquisition
# ---------------------------

image_path = "input.jpg"
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found!")
    exit()

img = cv2.resize(img, (512, 512))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("outputs/original.png", img)
cv2.imwrite("outputs/grayscale.png", gray)

# ---------------------------
# Task 3: Noise Addition
# ---------------------------

def add_gaussian_noise(image):
    noise = np.random.normal(0, 25, image.shape)
    noisy = image + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_salt_pepper(image, prob=0.02):
    noisy = np.copy(image)
    total = image.size

    salt = int(prob * total / 2)
    pepper = int(prob * total / 2)

    coords = [np.random.randint(0, i - 1, salt) for i in image.shape]
    noisy[coords[0], coords[1]] = 255

    coords = [np.random.randint(0, i - 1, pepper) for i in image.shape]
    noisy[coords[0], coords[1]] = 0

    return noisy

gaussian_noise = add_gaussian_noise(gray)
sp_noise = add_salt_pepper(gray)

cv2.imwrite("outputs/gaussian_noise.png", gaussian_noise)
cv2.imwrite("outputs/sp_noise.png", sp_noise)

# ---------------------------
# Restoration
# ---------------------------

mean = cv2.blur(gaussian_noise, (5,5))
median = cv2.medianBlur(sp_noise, 5)
gaussian = cv2.GaussianBlur(gaussian_noise, (5,5), 0)

cv2.imwrite("outputs/mean.png", mean)
cv2.imwrite("outputs/median.png", median)
cv2.imwrite("outputs/gaussian.png", gaussian)

# ---------------------------
# Enhancement
# ---------------------------

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
enhanced = clahe.apply(gray)

cv2.imwrite("outputs/enhanced.png", enhanced)

# ---------------------------
# Segmentation
# ---------------------------

_, global_thresh = cv2.threshold(enhanced, 127, 255, cv2.THRESH_BINARY)
_, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imwrite("outputs/global.png", global_thresh)
cv2.imwrite("outputs/otsu.png", otsu)

# ---------------------------
# Morphology
# ---------------------------

kernel = np.ones((3,3), np.uint8)
dilated = cv2.dilate(otsu, kernel, 1)
eroded = cv2.erode(otsu, kernel, 1)

cv2.imwrite("outputs/dilated.png", dilated)
cv2.imwrite("outputs/eroded.png", eroded)

# ---------------------------
# Edge Detection
# ---------------------------

sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=5)
sobel = np.uint8(sobel)

canny = cv2.Canny(gray, 100, 200)

cv2.imwrite("outputs/sobel.png", sobel)
cv2.imwrite("outputs/canny.png", canny)

# ---------------------------
# Contours
# ---------------------------

contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_img = img.copy()

for cnt in contours:
    if cv2.contourArea(cnt) > 500:
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(contour_img, (x,y), (x+w,y+h), (0,255,0), 2)

cv2.imwrite("outputs/contours.png", contour_img)

# ---------------------------
# Feature Extraction
# ---------------------------

orb = cv2.ORB_create()
kp, des = orb.detectAndCompute(gray, None)

orb_img = cv2.drawKeypoints(img, kp, None, color=(0,255,0))
cv2.imwrite("outputs/orb.png", orb_img)

# ---------------------------
# Metrics
# ---------------------------

def mse(a,b):
    return np.mean((a-b)**2)

def psnr(a,b):
    m = mse(a,b)
    return 20 * math.log10(255.0 / math.sqrt(m))

mse_val = mse(gray, enhanced)
psnr_val = psnr(gray, enhanced)
ssim_val = ssim(gray, enhanced)

print("\n--- METRICS ---")
print(f"MSE: {mse_val:.2f}")
print(f"PSNR: {psnr_val:.2f} dB")
print(f"SSIM: {ssim_val:.4f}")

# ---------------------------
# Final Visualization
# ---------------------------

plt.figure(figsize=(14,10))

images = [img, gaussian_noise, mean, enhanced, otsu, orb_img]
titles = ["Original", "Noisy", "Restored", "Enhanced", "Segmented", "Features"]

for i in range(6):
    plt.subplot(2,3,i+1)
    if len(images[i].shape) == 2:
        plt.imshow(images[i], cmap='gray')
    else:
        plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.savefig("outputs/final_pipeline.png")
plt.show()

# ---------------------------
# Conclusion
# ---------------------------

print("\n--- CONCLUSION ---")
print("- Noise significantly degrades image quality.")
print("- Filtering improves clarity but may blur edges.")
print("- CLAHE enhances contrast effectively.")
print("- Otsu segmentation performs better automatically.")
print("- ORB features help identify key regions.")