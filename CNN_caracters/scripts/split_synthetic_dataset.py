import os
import random

script_dir = os.path.dirname(os.path.abspath(__file__))

base_dir = os.path.abspath(os.path.join(script_dir, "..", "data"))

input_file = os.path.join(base_dir, "synthetic_chars", "ground_truth.txt")
train_file = os.path.join(base_dir, "train_labels.txt")
val_file   = os.path.join(base_dir, "val_labels.txt")

train_ratio = 0.8

with open(input_file, "r") as f:
    lines = f.readlines()

random.shuffle(lines)

split_idx = int(len(lines) * train_ratio)
train_lines = lines[:split_idx]
val_lines   = lines[split_idx:]

with open(train_file, "w") as f:
    f.writelines(train_lines)

with open(val_file, "w") as f:
    f.writelines(val_lines)

print(f"Train: {len(train_lines)} samples")
print(f"Validation: {len(val_lines)} samples")
print(f"Archivos creados en: {train_file}, {val_file}")
