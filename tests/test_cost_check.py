"""Unit tests for the shared background sample and the cost projection."""
import numpy as np
import pytest

from haistudy.explain import background_sample, projected_hours


def test_background_is_a_repeatable_draw_without_repeats():
    X = np.arange(1000.0).reshape(-1, 1)
    a, b = background_sample(X, 100, 7001), background_sample(X, 100, 7001)
    np.testing.assert_array_equal(a, b)
    assert len(np.unique(a)) == 100
    assert not np.array_equal(a, background_sample(X, 100, 7002))


def test_projected_hours():
    # Two models at 3.6 s per window over 1,000 windows: one hour each.
    assert projected_hours([3.6, 3.6], 1000) == pytest.approx(2.0)
