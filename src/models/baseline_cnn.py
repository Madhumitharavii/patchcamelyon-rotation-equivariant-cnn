"""Lightweight from-scratch CNN baseline (no pretrained weights), ~0.39M parameters."""
import torch
import torch.nn as nn


def _block(cin, cout, pool=True):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class BaselineCNN(nn.Module):
    """3x96x96 -> [conv-bn-relu-pool]x3 -> conv-bn-relu -> GAP -> linear -> 1 logit."""

    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.features = nn.Sequential(
            _block(3, c1), _block(c1, c2), _block(c2, c3), _block(c3, c4, pool=False)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(c4, 1)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1)).squeeze(1)


if __name__ == "__main__":
    m = BaselineCNN()
    print("BaselineCNN params:", sum(p.numel() for p in m.parameters()))
    print(m(torch.randn(2, 3, 96, 96)).shape)
