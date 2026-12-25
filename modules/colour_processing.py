import cv2
import numpy as np

def convert_to_hsv(img_rgb):
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

def isolate_rgb_channel(img_rgb, channel="Red"):
    r, g, b = cv2.split(img_rgb)
    zeros = np.zeros_like(r)
    if channel == "Red":
        return cv2.merge([r, zeros, zeros])
    elif channel == "Green":
        return cv2.merge([zeros, g, zeros])
    elif channel == "Blue":
        return cv2.merge([zeros, zeros, b])
    return img_rgb

def hsv_color_mask(img_rgb, h_min=90, h_max=130):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([h_min, 50, 50]), np.array([h_max, 255, 255]))
    return cv2.bitwise_and(img_rgb, img_rgb, mask=mask)