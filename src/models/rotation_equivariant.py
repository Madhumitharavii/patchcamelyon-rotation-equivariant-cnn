"""p4 (C4 rotation) group-equivariant CNN (Cohen & Welling, 2016 style) in plain PyTorch.

Feature maps on p4 have shape (B, C, 4, H, W): a channel axis, a rotation axis r in {0,1,2,3}
(multiples of 90 degrees) and space. Let R be a 90-degree spatial rotation
(torch.rot90(., 1, dims=(-2,-1))). The group action on a p4 feature map f is

    (R . f)[:, :, r] = rot90( f[:, :, (r - 1) mod 4] )     (rotate space + cyclically shift r)

EQUIVARIANCE (intermediate layers):  Phi(R x) = R . Phi(x)
INVARIANCE   (after group + spatial pooling): Psi(R x) = Psi(x)

Both properties are checked numerically in tests/test_equivariance.py; the code below does not
claim them by construction alone.

Exactness conditions used here:
  * odd kernels with symmetric zero padding, stride 1 (rotation commutes with the conv grid),
  * 2x2 max-pool with stride 2 on EVEN spatial sizes (96 -> 48 -> 24 -> 12): pooling windows map
    onto pooling windows under rot90,
  * BatchNorm statistics shared across the rotation axis (BatchNorm3d over (C, 4, H, W)),
  * pointwise ReLU.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rot_p4(f: torch.Tensor, k: int = 1) -> torch.Tensor:
    """Apply the p4 group action of rotation by k*90 degrees to a (B, C, 4, H, W) feature map."""
    return torch.roll(torch.rot90(f, k, dims=(-2, -1)), shifts=k, dims=2)


class LiftingConv(nn.Module):
    """Z2 -> p4. Output rotation channel r uses the base filter rotated by r*90 degrees."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.cout, self.pad = cout, k // 2
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")

    def forward(self, x):
        w = torch.stack([torch.rot90(self.weight, r, dims=(-2, -1)) for r in range(4)], dim=1)  # (Cout,4,Cin,k,k)
        w = w.reshape(self.cout * 4, *self.weight.shape[1:])
        y = F.conv2d(x, w, padding=self.pad)
        return y.view(x.shape[0], self.cout, 4, *y.shape[-2:])


class GroupConv(nn.Module):
    """p4 -> p4. Filter for output rotation r:  W_r[:, :, s] = rot90^r( W[:, :, (s - r) mod 4] )."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.cin, self.cout, self.pad = cin, cout, k // 2
        self.weight = nn.Parameter(torch.empty(cout, cin, 4, k, k))
        nn.init.kaiming_normal_(self.weight.view(cout, cin * 4, k, k), nonlinearity="relu")

    def forward(self, x):
        B, C, G, H, W = x.shape
        ws = []
        for r in range(4):
            wr = torch.roll(self.weight, shifts=r, dims=2)          # input-rotation axis shift
            wr = torch.rot90(wr, r, dims=(-2, -1))                   # spatial rotation
            ws.append(wr)
        w = torch.stack(ws, dim=1).reshape(self.cout * 4, self.cin * 4, *self.weight.shape[-2:])
        y = F.conv2d(x.reshape(B, C * 4, H, W), w, padding=self.pad)
        return y.view(B, self.cout, 4, *y.shape[-2:])


class GBlock(nn.Module):
    def __init__(self, conv, cout, pool=True):
        super().__init__()
        self.conv, self.bn, self.pool = conv, nn.BatchNorm3d(cout), pool

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        if self.pool:
            B, C, G, H, W = x.shape
            x = F.max_pool2d(x.reshape(B, C * G, H, W), 2).view(B, C, G, H // 2, W // 2)
        return x


class P4CNN(nn.Module):
    """Lifting conv + 3 group convs (p4), then rotation (group) pooling + global average pooling.

    Default widths (16, 32, 64, 128) give ~0.39M parameters, matched to BaselineCNN (32..256).
    NOTE: parameter-matched, not FLOP-matched: each p4 channel carries 4 orientation maps.
    """

    def __init__(self, widths=(16, 32, 64, 128)):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.features = nn.Sequential(
            GBlock(LiftingConv(3, c1), c1),
            GBlock(GroupConv(c1, c2), c2),
            GBlock(GroupConv(c2, c3), c3),
            GBlock(GroupConv(c3, c4), c4, pool=False),
        )
        self.head = nn.Linear(c4, 1)

    def equivariant_features(self, x):
        """(B, C, 4, H, W) p4 feature map -- expected to be EQUIVARIANT."""
        return self.features(x)

    def invariant_features(self, x):
        """Max over rotations then mean over space -- expected to be INVARIANT."""
        f = self.features(x)
        return f.amax(dim=2).mean(dim=(-2, -1))

    def forward(self, x):
        return self.head(self.invariant_features(x)).squeeze(1)


if __name__ == "__main__":
    m = P4CNN()
    print("P4CNN params:", sum(p.numel() for p in m.parameters()))
    print(m(torch.randn(2, 3, 96, 96)).shape)
