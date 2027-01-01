"""The two networks and the rules that turn their logits into predictions."""

import torch
from segmentation_models_pytorch import UnetPlusPlus
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

# Applied to the raw logit, as in the original notebook. It corresponds to a
# probability of about 0.62, not 0.5.
MASK_LOGIT_THRESHOLD = 0.5


def build_classifier(pretrained: bool = True) -> nn.Module:
    """ResNet-50 with a frozen backbone and a trainable two-layer head."""
    model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Linear(512, 1),
    )
    return model


def build_segmenter(pretrained: bool = True) -> nn.Module:
    """UNet++ with a ResNet-18 encoder and one output channel."""
    return UnetPlusPlus(
        encoder_name="resnet18",
        encoder_weights="imagenet" if pretrained else None,
        classes=1,
    )


def predict_labels(logits: torch.Tensor) -> torch.Tensor:
    return torch.round(torch.sigmoid(logits))


def predict_masks(logits: torch.Tensor) -> torch.Tensor:
    return (logits > MASK_LOGIT_THRESHOLD).float()
