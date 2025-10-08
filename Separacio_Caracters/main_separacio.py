import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def resize_and_pad(img, size=64):
    """Resize keeping aspect ratio and pad to square canvas."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.ones((size, size), dtype=np.uint8) * 0  # black background
    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas


def process_image_to_chars(img_path, show_chars=True, border_size=2):
    # Read image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: could not read image: {img_path}")
        return [], None
    
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # plt.imshow(hsv)
    # plt.show()

    # Blue range (EU band)
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

    # plt.imshow(mask_blue)
    # plt.show()

    # Find contours of potential plates
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # if contours:
    #     plate_contour = max(contours, key=cv2.contourArea)
    #     gray_plate = straighten_and_crop_plate(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), plate_contour)
    # else:
    #     gray_plate = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # plt.imshow(gray_plate)
    # plt.show()

    # # Remove blue band
    # contours, _ = cv2.findContours(gray_plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        img_no_blue = img[:, x+w:]
    else:
        img_no_blue = img.copy()

    # plt.imshow(img_no_blue)
    # plt.show()
    
    # Convert to grayscale
    gray = cv2.cvtColor(img_no_blue, cv2.COLOR_BGR2GRAY)

    # plt.imshow(gray)
    # plt.show()
    
    # Binarization (Otsu)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # plt.imshow(thresh)
    # plt.show()

    # Find contours of potential characters
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    chars = []
    if contours:
        char_contours = [cv2.boundingRect(c) for c in contours]
        char_contours.sort(key=lambda b: b[0])  # sort left to right

        plate_h, plate_w = thresh.shape[:2]
        plate_area = plate_h * plate_w

        for i, (x, y, w, h) in enumerate(char_contours):
            aspect_ratio = h / float(w)
            box_area = w * h

            # Filters: aspect ratio, area relative to plate, relative height
            if (1.0 < aspect_ratio < 5.0 and
                0.01*plate_area < box_area < 0.2*plate_area and
                0.3*plate_h < h < 0.9*plate_h):
                
                padded_char = thresh[max(y-border_size,0):y+h+border_size,
                                     max(x-border_size,0):x+w+border_size]
                norm_char = resize_and_pad(padded_char, size=64)
                chars.append(norm_char)

    # Show license plate and characters
    # if show_chars and chars:
    #     fig, axes = plt.subplots(1, len(chars)+1, figsize=(2*(len(chars)+1), 3))
        
    #     axes[0].imshow(cv2.cvtColor(img_no_blue, cv2.COLOR_BGR2RGB))
    #     axes[0].set_title("License Plate")
    #     axes[0].axis("off")

    #     for i, char_img in enumerate(chars):
    #         axes[i+1].imshow(char_img, cmap="gray")
    #         axes[i+1].set_title(f"Char {i+1}")
    #         axes[i+1].axis("off")
        
    #     plt.tight_layout()
    #     plt.show()

    # if chars:
    #     plt.imshow(chars[0], cmap="gray")
    #     plt.title("Primer caràcter extret")
    #     plt.axis("off")
    #     plt.show()

    #     print("Forma del caràcter:", chars[0].shape)
    #     print("Tipus de dades:", chars[0].dtype)
    #     print("Valors únics:", np.unique(chars[0]))
    # else:
    #     print("No s'han trobat caràcters.")

    return chars, thresh

if __name__ == "__main__":
    # crop_dir = "data/crops"
    # files = [f for f in os.listdir(crop_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # for f in files:
    #     img_path = os.path.join(crop_dir, f)
    #     chars, thresh = process_image_to_chars(img_path)

    chars, thresh = process_image_to_chars("IMG-20250911-WA0014_0.jpg")
    # chars, thresh = process_image_to_chars("PXL_20210921_094926329_0.jpg")
