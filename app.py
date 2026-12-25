import io
import streamlit as st
import cv2
import numpy as np
from PIL import Image

from modules import (
    enhancement,
    restoration,
    segmentation,
    morphology,
    colour_processing,
)

st.set_page_config(page_title="BAI515A Computer Vision App", layout="wide")
st.title("BAI515A – Interactive Image Processing Studio")
st.caption("Upload an image and choose a module from the sidebar to process it.")

uploaded_file = st.sidebar.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "bmp"])

module = st.sidebar.selectbox(
    "Select Processing Module",
    [
        "1. Image Enhancement",
        "2. Image Restoration",
        "3. Image Segmentation",
        "4. Morphological Operations",
        "5. Colour Image Processing",
    ],
)

if uploaded_file is None:
    st.info("Upload an image from the left sidebar to begin.")
    st.stop()

img_rgb = np.array(Image.open(uploaded_file).convert("RGB"))
img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

display_input = img_rgb.copy()
result_img = img_rgb.copy()
is_gray = False
explanation = ""

# --- 1. Image Enhancement ---
if module == "1. Image Enhancement":
    op = st.sidebar.radio("Operation", ["Histogram Equalization", "Brightness & Contrast", "Sharpening", "Gaussian Blur"])
    if op == "Histogram Equalization":
        result_img = enhancement.histogram_equalization(img_gray)
        is_gray = True
        explanation = "Spreads pixel intensities across the full range to improve global contrast."
    elif op == "Brightness & Contrast":
        alpha = st.sidebar.slider("Contrast (alpha)", 0.5, 3.0, 1.2, 0.1)
        beta = st.sidebar.slider("Brightness (beta)", -100, 100, 15)
        result_img = enhancement.adjust_brightness_contrast(img_rgb, alpha, beta)
        explanation = "Applies linear intensity scaling: Output = alpha * Input + beta."
    elif op == "Sharpening":
        result_img = enhancement.sharpen_image(img_rgb)
        explanation = "Convolves the image with a high-boost Laplacian kernel to accentuate edges."
    elif op == "Gaussian Blur":
        k = st.sidebar.slider("Kernel Size (odd)", 3, 21, 5, step=2)
        result_img = enhancement.gaussian_blur(img_rgb, k)
        explanation = "Smooths high-frequency detail using a weighted Gaussian average."

# --- 2. Image Restoration ---
elif module == "2. Image Restoration":
    noise_type = st.sidebar.radio("Add Noise", ["None (Original)", "Salt & Pepper", "Gaussian"])
    if noise_type == "Salt & Pepper":
        prob = st.sidebar.slider("Noise Density", 0.01, 0.15, 0.05, 0.01)
        display_input = restoration.add_salt_and_pepper_noise(img_rgb, prob)
    elif noise_type == "Gaussian":
        sigma = st.sidebar.slider("Noise Std Dev (sigma)", 5, 60, 25)
        display_input = restoration.add_gaussian_noise(img_rgb, sigma)

    filter_type = st.sidebar.radio("Restoration Filter", ["Median Filter", "Bilateral Filter", "Non-Local Means"])
    if filter_type == "Median Filter":
        k = st.sidebar.slider("Kernel Size (odd)", 3, 11, 3, step=2)
        result_img = restoration.apply_median_filter(display_input, k)
        explanation = "Replaces each pixel with the neighborhood median—ideal for Salt & Pepper noise."
    elif filter_type == "Bilateral Filter":
        d = st.sidebar.slider("Diameter", 5, 15, 9, step=2)
        result_img = restoration.apply_bilateral_filter(display_input, d)
        explanation = "Smooths noise while preserving sharp edges."
    elif filter_type == "Non-Local Means":
        h = st.sidebar.slider("Filter Strength (h)", 5, 25, 10)
        result_img = restoration.apply_nlm_denoising(display_input, h)
        explanation = "Averages similar patches across the image to reduce Gaussian noise."

# --- 3. Image Segmentation ---
elif module == "3. Image Segmentation":
    op = st.sidebar.radio("Method", ["Otsu's Thresholding", "Adaptive Thresholding", "Canny Edge Detection"])
    is_gray = True
    if op == "Otsu's Thresholding":
        result_img, t_val = segmentation.otsu_thresholding(img_gray)
        explanation = f"Automatically finds the optimal global threshold (computed value: {t_val:.1f})."
    elif op == "Adaptive Thresholding":
        block = st.sidebar.slider("Block Size (odd)", 3, 31, 11, step=2)
        c_val = st.sidebar.slider("Constant C", 0, 15, 2)
        result_img = segmentation.adaptive_thresholding(img_gray, block, c_val)
        explanation = "Computes local thresholds for each region to handle uneven lighting."
    elif op == "Canny Edge Detection":
        t1 = st.sidebar.slider("Lower Threshold", 10, 200, 100)
        t2 = st.sidebar.slider("Upper Threshold", 50, 300, 200)
        result_img = segmentation.canny_edge_detection(img_gray, t1, t2)
        explanation = "Detects edges using smoothing, gradient magnitude, non-max suppression, and hysteresis."

# --- 4. Morphological Operations ---
elif module == "4. Morphological Operations":
    op = st.sidebar.radio("Operation", ["Erosion", "Dilation", "Opening", "Closing"])
    k_size = st.sidebar.slider("Kernel Size (odd)", 3, 15, 5, step=2)
    shape = st.sidebar.selectbox("Kernel Shape", ["Rectangle", "Ellipse", "Cross"])
    result_img = morphology.apply_morph_operation(img_gray, op, k_size, shape)
    is_gray = True
    explanations = {
        "Erosion": "Shrinks white foreground regions and removes tiny noise specks.",
        "Dilation": "Expands white foreground regions and fills small holes.",
        "Opening": "Erosion followed by Dilation—removes isolated foreground noise.",
        "Closing": "Dilation followed by Erosion—closes small dark gaps inside objects.",
    }
    explanation = explanations[op]

# --- 5. Colour Image Processing ---
elif module == "5. Colour Image Processing":
    op = st.sidebar.radio("Operation", ["Convert to HSV", "Isolate RGB Channel", "HSV Color Masking"])
    if op == "Convert to HSV":
        result_img = colour_processing.convert_to_hsv(img_rgb)
        explanation = "Separates color (Hue, Saturation) from brightness (Value)."
    elif op == "Isolate RGB Channel":
        channel = st.sidebar.selectbox("Channel", ["Red", "Green", "Blue"])
        result_img = colour_processing.isolate_rgb_channel(img_rgb, channel)
        explanation = f"Displays only the {channel} channel of the RGB image."
    elif op == "HSV Color Masking":
        h_min = st.sidebar.slider("Hue Min", 0, 179, 90)
        h_max = st.sidebar.slider("Hue Max", 0, 179, 130)
        result_img = colour_processing.hsv_color_mask(img_rgb, h_min, h_max)
        explanation = "Masks the image to keep only pixels inside the chosen Hue range."

# --- Display Results ---
col1, col2 = st.columns(2)
with col1:
    st.subheader("Input Image")
    st.image(display_input, use_container_width=True)
with col2:
    st.subheader(f"Output – {module}")
    st.image(result_img, use_container_width=True, clamp=True, channels="GRAY" if is_gray else "RGB")

st.info(f"**How it works:** {explanation}")

# --- Download Processed Image ---
buf = io.BytesIO()
Image.fromarray(result_img).save(buf, format="PNG")
st.sidebar.download_button(
    label="Download Output Image",
    data=buf.getvalue(),
    file_name="processed_output.png",
    mime="image/png",
)