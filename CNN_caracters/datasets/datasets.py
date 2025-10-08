import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

# Conjunt de caràcters (dígits + lletres vàlides per matrícules)
charset = "0123456789BCDFGHJKLMNPQRSTVWXYZ"
char_to_idx = {char: i for i, char in enumerate(charset)}
idx_to_char = {i: char for i, char in enumerate(charset)}

# Transforms (resizing + normalització segons ResNet)
default_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ResNet espera 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class CNNDataset(Dataset):
    def __init__(self, ground_truth_file, root_dir="data", transform=default_transform):
        """
        ground_truth_file: fitxer amb format -> <path_relatiu>\t<label>
        root_dir: carpeta arrel on són les imatges
        """
        self.images = []
        self.labels = []
        self.transform = transform

        # Ruta absoluta del fitxer ground truth
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gt_path = os.path.join(base_dir, ground_truth_file)

        # Ruta absoluta al directori data
        self.root_dir = os.path.join(base_dir, root_dir)

        # Llegim ground truth
        with open(gt_path, "r") as file:
            for line in file:
                path, label = line.strip().split("\t")  # <img_path>\t<char>
                full_path = os.path.join(self.root_dir, path) \
                    if not os.path.isabs(path) else path
                self.images.append(full_path)
                self.labels.append(label)

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')  # ResNet espera 3 canals
        if self.transform:
            img = self.transform(img)
        label_idx = char_to_idx[self.labels[idx]]
        return img, label_idx
