import cv2
import numpy as np

def adjust_brightness_contrast(img_rgb, alpha=1.2, beta=15):
    return cv2.convertScaleAbs(img_rgb, alpha=alpha, beta=beta)

def histogram_equalization(img_gray):
    return cv2.equalizeHist(img_gray)

def sharpen_image(img_rgb):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img_rgb, -1, kernel)

def gaussian_blur(img_rgb, ksize=5):
    return cv2.GaussianBlur(img_rgb, (ksize, ksize), 0)