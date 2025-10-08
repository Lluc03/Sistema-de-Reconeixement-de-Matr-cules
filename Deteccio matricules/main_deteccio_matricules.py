from ultralytics import YOLO
import torch


if __name__ == "__main__":
    # 0. Check if GPU is available
    print(torch.cuda.is_available())
    print(torch.cuda.get_device_name(0))

    # 1. Load a pre-trained model. We will use 'yolov8n.pt'. We alse can use 'yolov8s.pt' or 'yolo11n.pt'
    model = YOLO("yolov8n.pt")
    #model.to("cpu")

    # 2. Training (fine-tuning)
    model.train(
        data="data.yaml", # el fitxer YAML on hi ha la info necessària
        epochs = 50,
        imgsz = 640, # mida de les imatges
        batch = 16, # mida del batch (ajustar-ho s/ resultats i s/ GPU o CPU)
        name = "plates_detector" # nom de l'experiment. Es guardarà a runs/detect/
    )

    # 3. Validation
    metrics = model.val()

    # 4. Inference in new images
    results = model.predict(source="Deteccio matricules/data/Fotos Matricules XN/images/val", save=True, conf=0.25)
