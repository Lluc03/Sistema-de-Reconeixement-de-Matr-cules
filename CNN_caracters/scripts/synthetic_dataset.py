import os
import random
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageChops
import numpy as np

output_dir = "../data/synthetic_chars"
os.makedirs(output_dir, exist_ok=True)

num_images_per_char = 100
img_size = 64
char_set = "0123456789BCDFGHJKLMNPQRSTVWXYZ"
font_path = "MESPREG.ttf"

def augment_image(img):
    # --- Rotació lleugera ---
    if random.random() < 0.7:
        angle = random.uniform(-10, 10)
        img = img.rotate(angle, fillcolor=(0,0,0))
    
    # --- Trasllats petits ---
    if random.random() < 0.5:
        dx = random.randint(-2, 2)
        dy = random.randint(-2, 2)
        img = ImageChops.offset(img, dx, dy)
    
    # --- Escalat lleuger ---
    if random.random() < 0.3:
        scale = random.uniform(0.9, 1.1)
        new_w = max(1, int(img.width * scale))
        new_h = max(1, int(img.height * scale))
        img = img.resize((new_w, new_h), resample=Image.BILINEAR)
        padded = Image.new("RGB", (img_size, img_size), color=(0,0,0))
        x_offset = (img_size - new_w) // 2
        y_offset = (img_size - new_h) // 2
        padded.paste(img, (x_offset, y_offset))
        img = padded
    
    # --- Ajust minimal de contrast/brillo ---
    if random.random() < 0.3:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.9, 1.1))
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.9, 1.1))

    return img

for char in char_set:
    char_dir = os.path.join(output_dir, char)
    os.makedirs(char_dir, exist_ok=True)
    for i in range(num_images_per_char):
        # Crear imatge RGB amb fons negre
        img = Image.new("RGB", (img_size, img_size), color=(0,0,0))
        draw = ImageDraw.Draw(img)
        
        font_size = int(img_size * random.uniform(0.75, 0.85))
        font = ImageFont.truetype(font_path, font_size)
        
        bbox = draw.textbbox((0, 0), char, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        x_offset = random.randint(-1, 1)
        y_offset = random.randint(-1, 1)
        x = (img_size - w) // 2 - bbox[0] + x_offset
        y = (img_size - h) // 2 - bbox[1] + y_offset
        
        draw.text((x, y), char, font=font, fill=(255,255,255))
        
        img = augment_image(img)
        img.save(os.path.join(char_dir, f"{char}_{i}.jpg"))

print(f"Synthetic character dataset (RGB) generated in '{output_dir}'")

# Guardar ground truth
ground_truth_file = os.path.join(output_dir, "ground_truth.txt")
with open(ground_truth_file, "w") as f:
    for char in char_set:
        char_dir = os.path.join(output_dir, char)
        for img_name in os.listdir(char_dir):
            img_path = os.path.join(char_dir, img_name)
            label = char
            f.write(f"{img_path}\t{label}\n")

print(f"Ground truth saved to '{ground_truth_file}'")
