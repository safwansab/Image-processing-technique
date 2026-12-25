import cv2
import numpy as np

def add_salt_and_pepper_noise(img_rgb, prob=0.05):
    noisy = img_rgb.copy()
    rng = np.random.default_rng(42)
    rand_mat = rng.random(img_rgb.shape[:2])
    noisy[rand_mat < prob / 2] = 0
    noisy[rand_mat > 1 - prob / 2] = 255
    return noisy

def add_gaussian_noise(img_rgb, sigma=25):
    rng = np.random.default_rng(42)
    gauss = rng.normal(0, sigma, img_rgb.shape).astype(np.float32)
    noisy = np.clip(img_rgb.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return noisy

def apply_median_filter(img_rgb, ksize=3):
    return cv2.medianBlur(img_rgb, ksize)

def apply_bilateral_filter(img_rgb, d=9):
    return cv2.bilateralFilter(img_rgb, d, 75, 75)

def apply_nlm_denoising(img_rgb, h=10):
    return cv2.fastNlMeansDenoisingColored(img_rgb, None, h, h, 7, 21)