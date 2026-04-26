"""
Name: Shravan
Roll No: 2301010465
Course: Image Processing & Computer Vision
Unit: __________
Assignment Title: Medical Image Compression & Segmentation System
Date: 15-04-26
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("==============================================")
print(" Medical Image Compression & Segmentation ")
print("==============================================")

# Create output folder
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# ---------------------------
# Task 1: Load Image
# ---------------------------

image_path = "medical.jpg"  # Replace with your image
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Error: Image not found!")
    exit()

cv2.imwrite("outputs/original.png", img)

# ---------------------------
# Task 1: RLE Compression
# ---------------------------

def rle_encode(image):
    flat = image.flatten()
    encoding = []

    prev_pixel = flat[0]
    count = 1

    for pixel in flat[1:]:
        if pixel == prev_pixel:
            count += 1
        else:
            encoding.append((prev_pixel, count))
            prev_pixel = pixel
            count = 1

    encoding.append((prev_pixel, count))
    return encoding

rle_data = rle_encode(img)

# Calculate compression ratio
original_size = img.size
compressed_size = len(rle_data) * 2  # (value, count)

compression_ratio = original_size / compressed_size
storage_saving = (1 - (compressed_size / original_size)) * 100

print("\n--- COMPRESSION RESULTS ---")
print(f"Original Size: {original_size}")
print(f"Compressed Size: {compressed_size}")
print(f"Compression Ratio: {compression_ratio:.2f}")
print(f"Storage Saving: {storage_saving:.2f}%")

# Save RLE output as text
with open("outputs/rle_output.txt", "w") as f:
    f.write(str(rle_data[:100]))  # Save first 100 entries

# ---------------------------
# Task 2: Segmentation
# ---------------------------

# Global Thresholding
_, global_thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Otsu Thresholding
_, otsu_thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imwrite("outputs/global_thresh.png", global_thresh)
cv2.imwrite("outputs/otsu_thresh.png", otsu_thresh)

# ---------------------------
# Task 3: Morphology
# ---------------------------

kernel = np.ones((3, 3), np.uint8)

# Dilation
dilated = cv2.dilate(otsu_thresh, kernel, iterations=1)

# Erosion
eroded = cv2.erode(otsu_thresh, kernel, iterations=1)

cv2.imwrite("outputs/dilated.png", dilated)
cv2.imwrite("outputs/eroded.png", eroded)

# ---------------------------
# Task 4: Visualization
# ---------------------------

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(global_thresh, cmap='gray')
plt.title("Global Threshold")
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(otsu_thresh, cmap='gray')
plt.title("Otsu Threshold")
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(dilated, cmap='gray')
plt.title("Dilation")
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(eroded, cmap='gray')
plt.title("Erosion")
plt.axis('off')

plt.tight_layout()
plt.savefig("outputs/comparison.png")
plt.show()

# ---------------------------
# Analysis
# ---------------------------

print("\n--- ANALYSIS ---")

print("\n1. Compression:")
print("- RLE works well for medical images with large uniform regions.")
print("- High redundancy improves compression efficiency.")

print("\n2. Segmentation:")
print("- Global threshold is simple but not adaptive.")
print("- Otsu’s method gives better separation automatically.")

print("\n3. Morphology:")
print("- Dilation fills gaps and enhances regions.")
print("- Erosion removes noise and small artifacts.")

print("\n4. Clinical Relevance:")
print("- Segmentation helps isolate tumors or bones.")
print("- Accurate segmentation improves diagnosis and analysis.")