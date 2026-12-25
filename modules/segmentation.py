import cv2

def otsu_thresholding(img_gray):
    thresh_val, result = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result, thresh_val

def adaptive_thresholding(img_gray, block_size=11, c_val=2):
    return cv2.adaptiveThreshold(
        img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c_val
    )

def canny_edge_detection(img_gray, lower=100, upper=200):
    return cv2.Canny(img_gray, lower, upper)