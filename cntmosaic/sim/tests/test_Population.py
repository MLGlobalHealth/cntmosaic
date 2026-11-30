"""Tests for Population: rounded sizes P, totals ref_age_dist and shares Q."""

import numpy as np
import pytest

from .._Population import Population
from .._Stratification import Stratification

REF = np.array([1000, 1503, 2007, 1801, 1199])


def _single():
    return Population(Stratification("gender", 2, REF, labels=["M", "F"], seed=42))


def _multi():
    return Population([
        Stratification("gender", 2, REF, labels=["M", "F"], seed=42),
        Stratification("region", 3, REF, labels=["U", "S", "R"], seed=43),
    ])


@pytest.mark.parametrize("make_pop", [_single, _multi])
def test_totals_and_shares_follow_rounded_sizes(make_pop):
    pop = make_pop()
    assert np.issubdtype(pop.P.dtype, np.integer)
    np.testing.assert_array_equal(pop.ref_age_dist, pop.P.sum(axis=0))
    np.testing.assert_allclose(pop.Q.sum(axis=0), 1.0)
    np.testing.assert_allclose(pop.Q * pop.ref_age_dist[None, :], pop.P)


def test_multi_sizes_are_rounded_product_of_shares():
    pop = _multi()
    gender, region = pop.strats
    expected = np.round(
        np.array([gender.Q[g] * region.Q[r] for g in range(2) for r in range(3)])
        * REF[None, :]
    ).astype(int)
    np.testing.assert_array_equal(pop.P, expected)


def test_zero_total_raises():
    # At age 1, each variable keeps ~1 person per category, but each of the
    # 6 joint strata gets ~1/3 of a person and rounds to zero.
    ref = np.array([1000, 2, 2000])
    pop = Population([
        Stratification("gender", 2, ref, labels=["M", "F"], seed=0),
        Stratification("region", 3, ref, labels=["U", "S", "R"], seed=1),
    ])
    with pytest.raises(ValueError, match=r"age indices \[1\]"):
        _ = pop.ref_age_dist


def test_zero_total_raises_when_a_variable_is_empty():
    ref = np.array([1000, 0, 2000])
    pop = Population([
        Stratification("gender", 2, ref, labels=["M", "F"], seed=0),
        Stratification("region", 3, ref, labels=["U", "S", "R"], seed=1),
    ])
    with pytest.raises(ValueError, match=r"age indices \[1\]"):
        _ = pop.ref_age_dist


@pytest.mark.parametrize("make_pop", [_single, _multi])
def test_sample_refreshes_sizes_totals_and_shares(make_pop):
    pop = make_pop()
    P_old = pop.P.copy()
    pop.sample(seed=999)
    assert not np.array_equal(pop.P, P_old)
    np.testing.assert_array_equal(pop.ref_age_dist, pop.P.sum(axis=0))
    np.testing.assert_allclose(pop.Q * pop.ref_age_dist[None, :], pop.P)
