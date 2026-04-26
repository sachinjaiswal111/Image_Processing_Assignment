"""
Name: Shravan
Roll No: 2301010465
Course: Image Processing & Computer Vision
Unit: __________
Assignment Title: Feature-Based Traffic Monitoring System
Date: 15-04-26
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("==============================================")
print(" Feature-Based Traffic Monitoring System ")
print("==============================================")

# Create output folder
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# ---------------------------
# Task 1: Load Image
# ---------------------------

image_path = "traffic.jpg"  # Replace with your image
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imwrite("outputs/original.png", img)

# ---------------------------
# Task 1: Edge Detection
# ---------------------------

# Sobel
sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
sobel = cv2.magnitude(sobelx, sobely)
sobel = np.uint8(sobel)

# Canny
canny = cv2.Canny(gray, 100, 200)

cv2.imwrite("outputs/sobel.png", sobel)
cv2.imwrite("outputs/canny.png", canny)

# ---------------------------
# Task 2: Contours & Objects
# ---------------------------

contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

img_contours = img.copy()

print("\n--- OBJECT MEASUREMENTS ---")

for i, cnt in enumerate(contours):
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    if area > 500:  # Filter small noise
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img_contours, (x, y), (x+w, y+h), (0, 255, 0), 2)

        print(f"Object {i+1}: Area={area:.2f}, Perimeter={perimeter:.2f}")

cv2.imwrite("outputs/contours.png", img_contours)

# ---------------------------
# Task 3: Feature Extraction
# ---------------------------

# ORB Feature Detector
orb = cv2.ORB_create(nfeatures=500)
keypoints, descriptors = orb.detectAndCompute(gray, None)

img_orb = cv2.drawKeypoints(img, keypoints, None, color=(0,255,0))

cv2.imwrite("outputs/orb_features.png", img_orb)

# ---------------------------
# Task 4: Visualization
# ---------------------------

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(sobel, cmap='gray')
plt.title("Sobel Edges")
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(canny, cmap='gray')
plt.title("Canny Edges")
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(cv2.cvtColor(img_orb, cv2.COLOR_BGR2RGB))
plt.title("ORB Features")
plt.axis('off')

plt.tight_layout()
plt.savefig("outputs/comparison.png")
plt.show()

# ---------------------------
# Analysis
# ---------------------------

print("\n--- ANALYSIS ---")

print("\n1. Edge Detection:")
print("- Sobel detects gradients but produces thicker edges.")
print("- Canny gives sharper and more accurate edges.")

print("\n2. Object Representation:")
print("- Contours help detect vehicle shapes.")
print("- Bounding boxes localize objects.")

print("\n3. Feature Extraction:")
print("- ORB detects keypoints efficiently.")
print("- Useful for tracking vehicles across frames.")

print("\n4. Traffic Monitoring Application:")
print("- Edge detection → lane detection")
print("- Contours → vehicle detection")
print("- Features → tracking and recognition")