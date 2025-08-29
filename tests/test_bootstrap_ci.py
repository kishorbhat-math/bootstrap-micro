import numpy as np
import pytest
from utils import bootstrap_ci

def test_constant_input_single_sample():
    x = np.ones(100)
    lo, hi = bootstrap_ci(x, None, n=2000, bca=True, random_state=0)
    assert np.isclose(lo, 1.0)
    assert np.isclose(hi, 1.0)

def test_constant_inputs_two_sample():
    x = np.ones(50)
    y = np.ones(75)
    lo, hi = bootstrap_ci(x, y, n=2000, bca=True, random_state=1)
    assert np.isclose(lo, 0.0)
    assert np.isclose(hi, 0.0)

def test_percentile_flag():
    rng = np.random.default_rng(42)
    x = rng.normal(0, 1, 200)
    y = rng.normal(0, 1, 200)
    lo_p, hi_p = bootstrap_ci(x, y, n=2000, bca=False, random_state=2)
    assert lo_p < hi_p

def test_input_validation():
    with pytest.raises(ValueError):
        bootstrap_ci([], None)

def test_reproducible_with_seed():
    x = np.arange(100.0)
    ci1 = bootstrap_ci(x, n=1500, bca=True, random_state=123)
    ci2 = bootstrap_ci(x, n=1500, bca=True, random_state=123)
    assert np.allclose(ci1, ci2)
