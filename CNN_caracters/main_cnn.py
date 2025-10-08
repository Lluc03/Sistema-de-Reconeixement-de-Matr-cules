import os
import random
import torch
import numpy as np
import seaborn as sns
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from datasets.datasets import CNNDataset, char_to_idx
from training.train import train
from training.validate import validate
from models.cnn_plate import CNNResNet34
from sklearn.metrics import confusion_matrix, classification_report


def visualize_predictions(model, dataset, device, num_samples=16, save_path="results_cnn/predictions.png"):
    model.eval()
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()

    # Tomar algunas imágenes aleatorias
    indices = random.sample(range(len(dataset)), num_samples)

    with torch.no_grad():
        for ax, idx in zip(axes, indices):
            img, label_idx = dataset[idx]
            input_tensor = img.unsqueeze(0).to(device)
            output = model(input_tensor)
            pred_idx = output.argmax(dim=1).item()

            # Convertir índices a caracteres
            idx_to_char = {v:k for k,v in char_to_idx.items()}
            gt_char = idx_to_char[label_idx]
            pred_char = idx_to_char[pred_idx]

            # Mostrar imagen con título
            if img.dim() == 3 and img.shape[0] == 1:  # Si es (1, H, W)
                ax.imshow(img.squeeze(0).cpu(), cmap='gray')
            else:
                ax.imshow(img.permute(1, 2, 0).cpu(), cmap='gray')
            ax.set_title(f"GT: {gt_char} | Pred: {pred_char}")
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Example predictions saved in {save_path}")


def plot_confusion_matrix(model, dataset, device, save_path="results_cnn/confusion_matrix.png"):
    model.eval()
    all_predictions = []
    all_labels = []
    
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2)
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Convertir índices a caracteres
    idx_to_char = {v: k for k, v in char_to_idx.items()}
    
    # Generar etiquetas para los ejes
    class_names = [idx_to_char[i] for i in range(len(idx_to_char))]
    
    # Calcular matriz de confusión
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Crear figura
    plt.figure(figsize=(12, 10))
    
    # Normalizar por filas (para ver recall por clase)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Crear heatmap
    sns.heatmap(cm_normalized, 
                annot=True, 
                fmt='.2f', 
                cmap='Blues',
                xticklabels=class_names, 
                yticklabels=class_names,
                cbar_kws={'label': 'Precisión'})
    
    plt.title('Matriu de Confusió - Precisió per Classe', fontsize=16, pad=20)
    plt.xlabel('Predicció', fontsize=12)
    plt.ylabel('Etiqueta Real', fontsize=12)
    
    # Rotar etiquetas para mejor legibilidad
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Matriu de confusió guardada a {save_path}")


def main():
    batch_size = 16
    epochs = 10  # AUMENTADO: de 20 a 25 épocas
    lr = 1e-4  # AUMENTADO: de 1e-4 a 5e-4 para convergencia más rápida
    num_classes = len(char_to_idx)

    # Create folder with results
    results_dir = "results_cnn"
    os.makedirs(results_dir, exist_ok=True)

    # Datasets
    train_dataset = CNNDataset("data/train_labels.txt")
    val_dataset   = CNNDataset("data/val_labels.txt")

    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Estic amb la GPU?", torch.cuda.is_available())

    # Model, loss, optimizer
    model = CNNResNet34(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    
    # CAMBIO: Usar AdamW en lugar de Adam, con weight decay
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # AÑADIR: Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    # Historicals
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    # Training
    for epoch in range(epochs):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # AÑADIR: Usar el scheduler
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
    # Save model
    torch.save(model.state_dict(), "resnet_char_classifier.pth")
    print("Model saved in resnet_char_classifier.pth")

    # Matriz de confusión
    plot_confusion_matrix(model, val_dataset, device)

    # Graphics
    epochs_range = range(1, epochs+1)

    # Loss
    plt.figure()
    plt.plot(epochs_range, train_losses, label="Train Loss")
    plt.plot(epochs_range, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, "loss_curve.png"))
    plt.close()

    # Accuracy
    plt.figure()
    plt.plot(epochs_range, train_accuracies, label="Train Accuracy")
    plt.plot(epochs_range, val_accuracies, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train vs Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, "accuracy_curve.png"))
    plt.close()

    print(f"Plots saved in {results_dir}/")

    visualize_predictions(model, val_dataset, device)

if __name__ == "__main__":
    main()