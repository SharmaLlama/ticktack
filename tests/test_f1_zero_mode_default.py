"""F1: one declared ``zero_mode`` default on every spectral kernel.

Before the fix, ``SumSpectrum`` (and any custom kernel) had no ``zero_mode``
attribute, and the three optimiser sites in ``fields.py`` each guessed a
different default through ``getattr`` (False, True, False).
"""

from pathlib import Path

import pytest

import ticktack.fields as F


class _Bare(F.SpectralKernel):
    """Custom kernel that does not mention zero_mode."""


def _kernels_without_explicit_zero_mode():
    return [
        _Bare(),
        F.SumSpectrum([F.MaternSpectrum(sigma=0.3, length_yr=5.0, order=1.5, zero_mode=True)]),
    ]


@pytest.mark.parametrize("kernel", _kernels_without_explicit_zero_mode())
def test_every_kernel_declares_zero_mode(kernel):
    assert kernel.zero_mode is False


def test_documented_default_is_false():
    assert F.SpectralKernel.zero_mode is False


def test_no_getattr_zero_mode_fallbacks_remain():
    for path in Path(F.__file__).parent.glob("*.py"):
        assert 'getattr(kern_opt, "zero_mode"' not in path.read_text(encoding="utf-8")
