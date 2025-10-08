import torch
import torch.nn as nn
import torchvision.models as models

class CNNResNet34(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        resnet = models.resnet34(pretrained=pretrained)
        
        # Primera capa igual que el model entrenat (7x7)
        resnet.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Treure la capa fully connected
        modules = list(resnet.children())[:-1]  
        self.cnn = nn.Sequential(*modules)
        
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(resnet.fc.in_features, num_classes)

    def forward(self, x):
        # x ha de ser (B, 3, H, W)
        if x.dim() == 3:  # (H, W, C)
            x = x.permute(2,0,1).unsqueeze(0)  # Convertir a (1, 3, H, W)
        elif x.dim() == 4 and x.shape[1] != 3:
            raise ValueError("Les imatges han de ser RGB amb 3 canals")
        
        x = self.cnn(x)  # (B, 512, 1, 1)
        x = torch.flatten(x, 1)  # (B, 512)
        #x = self.dropout(x)
        x = self.fc(x)  # (B, num_classes)
        return x
