import cv2

def get_binary_image(img_gray):
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def apply_morph_operation(img_gray, operation="Erosion", ksize=5, shape_name="Rectangle"):
    shapes = {
        "Rectangle": cv2.MORPH_RECT,
        "Ellipse": cv2.MORPH_ELLIPSE,
        "Cross": cv2.MORPH_CROSS,
    }
    kernel = cv2.getStructuringElement(shapes[shape_name], (ksize, ksize))
    binary = get_binary_image(img_gray)

    if operation == "Erosion":
        return cv2.erode(binary, kernel, iterations=1)
    elif operation == "Dilation":
        return cv2.dilate(binary, kernel, iterations=1)
    elif operation == "Opening":
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    elif operation == "Closing":
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary