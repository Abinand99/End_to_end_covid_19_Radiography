"""EfficientNet-based classifier for chest X-rays."""

from __future__ import annotations

from typing import Optional

import torch.nn as nn
from torchvision import models


class EfficientNetCOVID(nn.Module):
    """EfficientNet backbone with a small classification head.

    Args:
        num_classes: number of output classes.
        pretrained: load ImageNet weights for the backbone.
        unfreeze_layers: number of final feature blocks to fine-tune.
            ``-1``/``None`` trains the whole backbone, ``0`` trains only the head.
        model_name: torchvision EfficientNet variant (``efficientnet_b0`` ... ``efficientnet_b7``).
        dropout: dropout before the first linear layer of the head.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = True,
        unfreeze_layers: Optional[int] = 5,
        model_name: str = "efficientnet_b0",
        dropout: float = 0.3,
    ):
        super().__init__()
        if not model_name.startswith("efficientnet_b") or not hasattr(models, model_name):
            raise ValueError(f"Unsupported model '{model_name}'. Use one of efficientnet_b0 ... efficientnet_b7.")

        weights = models.get_model_weights(model_name).DEFAULT if pretrained else None
        self.base_model = getattr(models, model_name)(weights=weights)
        self.set_trainable_layers(unfreeze_layers)

        # Replace classifier (new layers are trainable by default).
        in_features = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )

    def set_trainable_layers(self, unfreeze_layers: Optional[int]) -> None:
        features = self.base_model.features
        if unfreeze_layers is None or unfreeze_layers < 0:
            for param in features.parameters():
                param.requires_grad = True
            return

        # Freeze early layers ...
        for param in features.parameters():
            param.requires_grad = False
        # ... and unfreeze the last `unfreeze_layers` blocks.
        if unfreeze_layers > 0:
            for param in features[-unfreeze_layers:].parameters():
                param.requires_grad = True

    def forward(self, x):
        return self.base_model(x)


def build_model(config: dict, pretrained: Optional[bool] = None) -> EfficientNetCOVID:
    """Create the model described by ``config['model']``.

    ``pretrained`` overrides the config value; pass ``False`` when the weights are about to
    be replaced by a checkpoint anyway (avoids downloading ImageNet weights).
    """
    model_cfg = config["model"]
    return EfficientNetCOVID(
        num_classes=len(config["data"]["classes"]),
        pretrained=model_cfg.get("pretrained", True) if pretrained is None else pretrained,
        unfreeze_layers=model_cfg.get("unfreeze_layers", 5),
        model_name=model_cfg.get("name", "efficientnet_b0"),
        dropout=model_cfg.get("dropout", 0.3),
    )
