"""Numerical equivariance / invariance tests for the p4 CNN.

Equivariance (intermediate p4 features):  Phi(R^k x) == R^k . Phi(x)  (spatial rot + cyclic shift)
Invariance   (pooled features / logit):   Psi(R^k x) == Psi(x)

Run:  .venv/bin/python -m pytest -q tests/test_equivariance.py -s
  or: .venv/bin/python tests/test_equivariance.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.baseline_cnn import BaselineCNN  # noqa: E402
from src.models.rotation_equivariant import GroupConv, LiftingConv, P4CNN, rot_p4  # noqa: E402

TOL = 1e-4  # relative error tolerance (float32, CPU)


def rel_err(a, b):
    return ((a - b).abs().max() / (b.abs().max() + 1e-12)).item(), (a - b).abs().mean().item()


def _model():
    torch.manual_seed(0)
    m = P4CNN().double().eval()
    # put non-trivial statistics into BN so the test is not vacuous
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm3d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.2, 0.2)
    return m


def test_layer_equivariance():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    lift, gc = LiftingConv(3, 4).double(), GroupConv(4, 5).double()
    for k in (1, 2, 3):
        xr = torch.rot90(x, k, dims=(-2, -1))
        e1, _ = rel_err(lift(xr), rot_p4(lift(x), k))
        f = lift(x)
        e2, _ = rel_err(gc(rot_p4(f, k)), rot_p4(gc(f), k))
        print(f"[layer] rot{90*k}: lifting rel.err={e1:.2e}  groupconv rel.err={e2:.2e}")
        assert e1 < TOL and e2 < TOL


def test_network_equivariance_and_invariance():
    m = _model()
    torch.manual_seed(2)
    x = torch.randn(2, 3, 96, 96, dtype=torch.float64)
    with torch.no_grad():
        f, inv, logit = m.equivariant_features(x), m.invariant_features(x), m(x)
        for k in (1, 2, 3):
            xr = torch.rot90(x, k, dims=(-2, -1))
            eq_max, eq_mae = rel_err(m.equivariant_features(xr), rot_p4(f, k))
            # Sanity: the equivariant map is NOT invariant (otherwise the test would be vacuous)
            naive, _ = rel_err(m.equivariant_features(xr), f)
            in_max, in_mae = rel_err(m.invariant_features(xr), inv)
            lg = (m(xr) - logit).abs().max().item()
            print(f"[net] rot{90*k}: equivariance rel.err={eq_max:.2e} (MAE {eq_mae:.2e}); "
                  f"f(Rx) vs f(x) rel.diff={naive:.2e} (should be large); "
                  f"invariance rel.err={in_max:.2e}; |logit diff|={lg:.2e}")
            assert eq_max < TOL and in_max < TOL and lg < TOL
            assert naive > 1e-2


def test_float32_mps_invariance():
    """Same check in float32 on the training device (MPS if available); looser tolerance."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = _model().float().to(dev)
    x = torch.randn(4, 3, 96, 96, device=dev)
    with torch.no_grad():
        f, lg = m.equivariant_features(x), m(x)
        for k in (1, 2, 3):
            xr = torch.rot90(x, k, dims=(-2, -1))
            e, _ = rel_err(m.equivariant_features(xr), rot_p4(f, k))
            d = (m(xr) - lg).abs().max().item()
            print(f"[{dev} fp32] rot{90*k}: equivariance rel.err={e:.2e}  |logit diff|={d:.2e}")
            assert e < 1e-3 and d < 1e-3


def test_baseline_is_not_invariant():
    """Control: the ordinary CNN is not rotation invariant (by design)."""
    torch.manual_seed(0)
    m = BaselineCNN().double().eval()
    x = torch.randn(2, 3, 96, 96, dtype=torch.float64)
    with torch.no_grad():
        d = (m(torch.rot90(x, 1, dims=(-2, -1))) - m(x)).abs().max().item()
    print(f"[control] baseline CNN |logit(Rx) - logit(x)| = {d:.2e}")
    assert d > 1e-6


if __name__ == "__main__":
    test_layer_equivariance()
    test_network_equivariance_and_invariance()
    test_float32_mps_invariance()
    test_baseline_is_not_invariant()
    print("ALL EQUIVARIANCE TESTS PASSED")
