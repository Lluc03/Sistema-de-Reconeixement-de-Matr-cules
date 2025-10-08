import os
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from Separacio_Caracters.main_separacio import process_image_to_chars
from CNN_caracters.models.cnn_plate import CNNResNet34

# Nombre de classes
ordered_chars = ['0','1','2','3','4','5','6','7','8','9',
                 'B','C','D','F','G','H','J',
                 'K','L','M','N','P','Q','R',
                 'S','T','V','W','X','Y','Z']
num_classes=len(ordered_chars)

# Crear instància del model
model = CNNResNet34(num_classes=num_classes)

# Carregar state_dict
state_dict = torch.load("resnet_char_classifier2.pth", map_location='cpu')  # o device
model.load_state_dict(state_dict)

# Moure a device i posar en mode avaluació
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Transform per la ResNet (224x224, 3 canals, normalització)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # mean/std típics per a models preentrenats en RGB
                         std=[0.229, 0.224, 0.225])
])

crop_dir = "data/crops"
files = [f for f in os.listdir(crop_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
print("Fitxers trobats:", files)

results = []

for f in files:
    img_path = os.path.join(crop_dir, f)
    chars, _ = process_image_to_chars(img_path)

    if len(chars) != 7:
        print(f"Matrícula amb format incorrecte: {img_path} (s'ha trobat {len(chars)} caràcters)")
        results.append({
            "image_path": img_path,
            "prediction": "FORMAT_ERR"
        })
        continue

    pred_str = ""
    for i, c in enumerate(chars):
        c_pil = Image.fromarray(c).convert("RGB")
        c_tensor = transform(c_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(c_tensor)

            if i < 4:  # primers 4 caràcters → números
                allowed_indices = list(range(10))
            else:      # últims 3 caràcters → lletres
                allowed_indices = list(range(10, len(ordered_chars)))

            filtered_output = torch.full_like(output, float('-inf'))
            filtered_output[0, allowed_indices] = output[0, allowed_indices]
            pred_idx = filtered_output.argmax(dim=1).item()

        pred_str += ordered_chars[pred_idx]

    results.append({
        "image_path": img_path,
        "prediction": pred_str
    })

# Crear DataFrame
df = pd.DataFrame(results)
print(df)

# Mostrar imatges amb predicció (opcional)
for idx, row in df.iterrows():
    img = cv2.imread(row["image_path"])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img)
    plt.title(row["prediction"])
    plt.axis("off")
    plt.show()
