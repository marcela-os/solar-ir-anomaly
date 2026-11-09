"""Model factory: ResNet18 with a new final layer for the solar IR classes."""
from torch import nn
from torchvision import models


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build a ResNet18 and replace its final layer with one that has num_classes outputs."""
    if name != 'resnet18':
        raise ValueError(f"{name} model is not supported")
    if pretrained:
        weights: models.ResNet18_Weights | None = models.ResNet18_Weights.DEFAULT
    else:
        weights = None
    model = models.resnet18(weights=weights)
    number_of_features = model.fc.in_features
    model.fc = nn.Linear(number_of_features, num_classes)
    return model

