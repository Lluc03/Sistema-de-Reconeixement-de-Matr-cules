from ultralytics import YOLO
import cv2
import os

plates_detection_path = "runs/detect/plates_detector/weights/best.pt"
images_path = "data/Fotos matricules"

def crop_plates(img, results, img_name, output_dir="data/crops"):
    """
    img: original image (numpy array)
    results: YOLO results for this image
    img_name: original image filename (used to name crops)
    output_dir: folder where cropped plates are saved
    return: list of paths of saved crops
    """
    os.makedirs(output_dir, exist_ok=True)
    crop_paths = []

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()  # coordinates [x1, y1, x2, y2]
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            # Keep coordinates inside the image
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img.shape[1], x2)
            y2 = min(img.shape[0], y2)

            crop = img[y1:y2, x1:x2]

            # Crop filename
            crop_name = f"{os.path.splitext(img_name)[0]}_{i}.jpg"
            crop_path = os.path.join(output_dir, crop_name)
            
            cv2.imwrite(crop_path, crop)
            crop_paths.append(crop_path)

    return crop_paths

def detect_plates():
    # Load YOLO model
    model = YOLO(plates_detection_path)

    # Iterate through all images
    for img_name in os.listdir(images_path):
        img_path = os.path.join(images_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read image {img_path}")
            continue

        # Detect license plates
        results = model(img_path)

        # Crop and save plates
        crop_paths = crop_plates(img, results, img_name)
        for crop_path in crop_paths:
            print(f"Crop saved: {crop_path}")

if __name__ == "__main__":
    os.makedirs("data/crops", exist_ok=True)
    detect_plates()
