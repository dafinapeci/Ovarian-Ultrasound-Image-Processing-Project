"""torchvision when it can be loaded, otherwise a plain-PyTorch copy of the parts the project uses.

Why this file exists: on Windows 11 with Smart App Control switched ON, the compiled torchvision
extension (torchvision/_C.pyd) is blocked ("[WinError 4551] An Application Control policy has
blocked this file") and ``import torchvision`` fails. Prediction (demo, GUI, evaluation,
robustness test) needs only three torchvision pieces:

  * the ResNet-18 ARCHITECTURE (the weights come from our own trained checkpoints),
  * Resize((224, 224), antialias=True) on a uint8 tensor,
  * Normalize(mean, std).

They are re-created below with the SAME module names (conv1, bn1, layer1..4, fc, ...), so the
same checkpoint files load without any key change. The fallback reproduces the stored test-set
probabilities (checked on all 94 test scans, see docs/phase6_demo_and_defense.md).
Training with the ImageNet weights and the random augmentations still needs real torchvision.
"""
from __future__ import annotations

import torch
from torch import nn

try:
    from torchvision.models import ResNet18_Weights, resnet18
    from torchvision.transforms import v2 as T
    HAVE_TORCHVISION = True
except (ImportError, OSError, RuntimeError):          # blocked or missing torchvision
    HAVE_TORCHVISION = False

    class ResNet18_Weights:                           # noqa: N801  (same name as torchvision)
        IMAGENET1K_V1 = "IMAGENET1K_V1"

    class BasicBlock(nn.Module):
        """Two 3x3 convolutions with a shortcut: out = relu(F(x) + x)  (He et al., 2016)."""

        def __init__(self, c_in: int, c_out: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(c_out)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
            self.downsample = None
            if stride != 1 or c_in != c_out:          # 1x1 convolution to match the shapes
                self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                                nn.BatchNorm2d(c_out))

        def forward(self, x):
            idt = x if self.downsample is None else self.downsample(x)
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + idt)

    class ResNet18(nn.Module):
        def __init__(self, n_classes: int = 1000):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
            self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
            self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
            self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(512, n_classes)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return self.fc(torch.flatten(self.avgpool(x), 1))

    def resnet18(weights=None):
        if weights is not None:
            raise RuntimeError("ImageNet weights need torchvision, which cannot be loaded on this "
                               "computer (see src/ovarian/models/tv_compat.py)")
        return ResNet18()

    class _Resize:
        """Bilinear resize with anti-aliasing, directly on the uint8 tensor (as torchvision)."""

        def __init__(self, size, antialias: bool = True):
            self.size, self.antialias = tuple(size), antialias

        def __call__(self, x):
            return nn.functional.interpolate(x[None], size=self.size, mode="bilinear",
                                             align_corners=False, antialias=self.antialias)[0]

    class _Normalize:
        def __init__(self, mean, std):
            self.mean = torch.tensor(mean).view(-1, 1, 1)
            self.std = torch.tensor(std).view(-1, 1, 1)

        def __call__(self, x):
            return (x - self.mean) / self.std

    class _Compose:
        def __init__(self, fns):
            self.fns = fns

        def __call__(self, x):
            for f in self.fns:
                x = f(x)
            return x

    def _needs_torchvision(*_a, **_k):
        raise RuntimeError("random augmentations (training) need torchvision, which cannot be "
                           "loaded on this computer (see src/ovarian/models/tv_compat.py)")

    class T:                                           # noqa: N801  (stands in for transforms.v2)
        Resize, Normalize, Compose = _Resize, _Normalize, _Compose
        RandomHorizontalFlip = RandomAffine = staticmethod(_needs_torchvision)
