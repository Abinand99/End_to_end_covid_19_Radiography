# Define the model
import torch.nn as nn
from torchvision import models

class EfficientNetCOVID(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super(EfficientNetCOVID, self).__init__()
        self.base_model = models.efficientnet_b0(pretrained=pretrained)

        # Freeze early layers
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Unfreeze later layers
        for param in self.base_model.features[-5:].parameters():
            param.requires_grad = True

        # Replace classifier
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.base_model(x)