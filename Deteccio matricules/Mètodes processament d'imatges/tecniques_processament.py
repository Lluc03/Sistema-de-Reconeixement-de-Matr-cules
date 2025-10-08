import cv2
import numpy as np
import os
import glob

def detect_license_plate(image_path, debug=False):
    # -------------------------------
    # 1. Input
    # -------------------------------
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # -------------------------------
    # 2. Blackhat (highlight dark regions on light background)
    # -------------------------------
    rectKern = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rectKern)

    # -------------------------------
    # 3. Scharr / Sobel X
    # -------------------------------
    gradX = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    gradX = np.absolute(gradX)
    (minVal, maxVal) = (np.min(gradX), np.max(gradX))
    gradX = ((gradX - minVal) / (maxVal - minVal) * 255).astype("uint8")

    # -------------------------------
    # 4. Morph + threshold
    # -------------------------------
    gradX = cv2.GaussianBlur(gradX, (5, 5), 0)
    _, thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    rectKern2 = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rectKern2)

    closed = cv2.erode(closed, None, iterations=2)
    closed = cv2.dilate(closed, None, iterations=2)

    # -------------------------------
    # 5. Candidates
    # -------------------------------
    contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = w / float(h)

        if 2 < aspect_ratio < 6 and w > 60 and h > 20:
            candidates.append((x, y, w, h))
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return candidates, image


if __name__ == "__main__":
    input_folder = "data/Fotos Matricules"
    output_folder = "data/Fotos Matriculas Detectadas"

    # Create output folder if not exists
    os.makedirs(output_folder, exist_ok=True)

    # Load all images (jpg, png, jpeg)
    image_paths = glob.glob(os.path.join(input_folder, "*.jpg")) + \
                  glob.glob(os.path.join(input_folder, "*.jpeg")) + \
                  glob.glob(os.path.join(input_folder, "*.png"))

    print(f"Found {len(image_paths)} images in {input_folder}")

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        output_path = os.path.join(output_folder, filename)

        candidates, output_img = detect_license_plate(img_path, debug=False)
        print(f"{filename} -> Detected candidates: {candidates}")

        cv2.imwrite(output_path, output_img)

    print(f"Processed images saved to: {output_folder}")
