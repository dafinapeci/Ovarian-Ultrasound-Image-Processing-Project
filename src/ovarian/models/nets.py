"""The two classifiers of Phase 5.

ResNet-18 (He et al., 2016), torchvision implementation with the official ImageNet weights
(IMAGENET1K_V1, file resnet18-f37072fd.pth, BSD-3 licensed torchvision). EXTERNAL component:
only the last fully connected layer is replaced (512 -> 5 classes); all layers are fine-tuned.
Chosen because Borna et al. (2025) report ResNet-18 as their best model (76.2 % accuracy) on
the same Normal / PCO / Dominant-Follicle data, which makes the results comparable.

SmallCNN: OWN architecture, trained from scratch (no external weights).
    stem   Conv 5x5 stride 2 (3 -> 32) + BatchNorm + ReLU             224 -> 112
    4 x    Conv 3x3 + BatchNorm + ReLU + MaxPool 2x2                  112 -> 7
           widths 32, 64, 128, 256
    head   global average pooling -> Dropout 0.3 -> Linear 256 -> 5
  ~0.4 M parameters, ~0.6 GFLOPs per 224x224 image (ResNet-18: 11.2 M, 1.8 GFLOPs).
  Design reasons: the stride-2 stem and one convolution per block keep CPU training cheap;
  BatchNorm stabilises training from scratch on few images; global average pooling instead of
  large dense layers keeps the parameter count small (less overfitting on ~850 images).
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 5, widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        blocks, c_in = [], 32
        for w in widths:
            blocks += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.stem(x)))


def build_model(name: str, n_classes: int = 5, pretrained: bool = True) -> nn.Module:
    """pretrained=False skips loading the ImageNet weights (used when a trained checkpoint
    is loaded right afterwards, e.g. in the demo, so no download or extra time is needed)."""
    if name == "resnet18":
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    if name == "smallcnn":
        return SmallCNN(n_classes)
    raise ValueError(name)


def gradcam_target(model: nn.Module, name: str) -> nn.Module:
    """Last convolutional stage, whose activations Grad-CAM weights by class gradients."""
    return model.layer4 if name == "resnet18" else model.features[-2]     # ReLU before last pool
