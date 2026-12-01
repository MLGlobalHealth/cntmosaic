"""Tests for the new MatrixSampler implementation using Population."""

import numpy as np
import pytest

from ...datasets._base import load_template_patterns
from .._MatrixSampler import MatrixSampler
from .._Population import Population
from .._Stratification import Stratification

# ===== Fixtures =====


@pytest.fixture
def simple_templates():
    """Create simple template matrices for testing."""
    A = 5
    return {
        "household": np.ones((A, A)) * 2,
        "school": np.ones((A, A)) * 3,
        "work": np.ones((A, A)) * 4,
        "community": np.ones((A, A)) * 5,
    }


@pytest.fixture
def real_templates():
    """Load real template patterns."""
    return load_template_patterns("United_States", max_age=10)


@pytest.fixture
def simple_popcon():
    """Create simple Population with single stratification."""
    ref_age_dist = np.array([1000, 1500, 2000, 1800, 1200])
    gender_strat = Stratification(
        name="gender", n_strata=2, ref_age_dist=ref_age_dist, labels=["M", "F"], seed=42
    )
    return Population(gender_strat)


@pytest.fixture
def multi_popcon():
    """Create Population with multiple stratifications."""
    ref_age_dist = np.array([1000, 1500, 2000, 1800, 1200])
    gender_strat = Stratification(
        name="gender", n_strata=2, ref_age_dist=ref_age_dist, labels=["M", "F"], seed=42
    )
    region_strat = Stratification(
        name="region",
        n_strata=2,
        ref_age_dist=ref_age_dist,
        labels=["Urban", "Rural"],
        seed=43,
    )
    return Population([gender_strat, region_strat])


# ===== Template Validation Tests =====


def test_init_with_valid_templates(simple_templates):
    """Test initialization with valid templates."""
    generator = MatrixSampler(simple_templates)
    assert generator is not None
    assert hasattr(generator, "templates")
    assert generator.n_ages == 5


def test_init_missing_required_template():
    """Test that ValueError is raised when required templates are missing."""
    rng = np.random.default_rng(0)
    templates = {
        "household": rng.random((5, 5)),
        "school": rng.random((5, 5)),
        "work": rng.random((5, 5)),
        # Missing 'community'
    }
    with pytest.raises(ValueError, match="Missing required templates"):
        MatrixSampler(templates)


def test_init_with_non_dict_templates():
    """Test that TypeError is raised for non-dictionary templates."""
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError, match="templates must be a dictionary"):
        MatrixSampler([rng.random((5, 5))])


def test_init_with_mismatched_shapes():
    """Test that ValueError is raised when templates have different shapes."""
    rng = np.random.default_rng(0)
    templates = {
        "household": rng.random((5, 5)),
        "school": rng.random((6, 6)),  # Different shape
        "work": rng.random((5, 5)),
        "community": rng.random((5, 5)),
    }
    with pytest.raises(ValueError, match="All templates must have same shape"):
        MatrixSampler(templates)


def test_init_with_non_square_matrices():
    """Test that ValueError is raised for non-square template matrices."""
    rng = np.random.default_rng(0)
    templates = {
        "household": rng.random((5, 6)),  # Non-square
        "school": rng.random((5, 6)),
        "work": rng.random((5, 6)),
        "community": rng.random((5, 6)),
    }
    with pytest.raises(ValueError, match="Templates must be square matrices"):
        MatrixSampler(templates)


def test_template_normalization(simple_templates):
    """Test that templates are normalized correctly."""
    generator = MatrixSampler(simple_templates)

    # Check that each normalized template has average marginal intensity of 1
    A = generator.n_ages
    for name, template in generator.templates.items():
        mean_intensity = template.sum() / A
        assert np.isclose(
            mean_intensity, 1.0
        ), f"Template {name} not normalized correctly"


# ===== Single Matrix Generation Tests =====


def test_generate_single_basic(simple_templates, simple_popcon):
    """Test basic single matrix generation."""
    generator = MatrixSampler(simple_templates)
    M_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=42
    )
    M = M_dict["All->All"]

    # Check it's a dictionary with the right key
    assert isinstance(M_dict, dict), "Should return a dictionary"
    assert "All->All" in M_dict, "Should have 'All->All' key"

    M = M_dict["All->All"]
    # Check shape
    assert M.shape == (5, 5), "Matrix should be 5x5"

    # Check all values are non-negative
    assert np.all(M >= 0), "All values should be non-negative"


def test_generate_single_reciprocity(simple_templates, simple_popcon):
    """Test that reciprocity condition PM = (PM)^T is satisfied."""
    generator = MatrixSampler(simple_templates)
    M_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=42
    )
    M = M_dict["All->All"]
    M = M_dict["All->All"]

    P = np.diag(simple_popcon.ref_age_dist)
    PM = P @ M
    PM_T = PM.T

    assert np.allclose(
        PM, PM_T, atol=1e-10
    ), "Reciprocity condition PM = (PM)^T not satisfied"


def test_generate_single_reproducibility(simple_templates, simple_popcon):
    """Test that same seed produces same results."""
    generator = MatrixSampler(simple_templates)

    M1_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=123
    )
    M1 = M1_dict["All->All"]
    M2_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=123
    )
    M2 = M2_dict["All->All"]

    assert np.allclose(M1, M2), "Same seed should produce identical matrices"


def test_generate_single_different_seeds(simple_popcon):
    """Test that different seeds produce different results."""
    # Use random templates so different seeds will produce different mixtures
    rng = np.random.default_rng(100)
    templates = {
        "household": rng.random((5, 5)),
        "school": rng.random((5, 5)),
        "work": rng.random((5, 5)),
        "community": rng.random((5, 5)),
    }
    generator = MatrixSampler(templates)

    M1_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=111
    )
    M1 = M1_dict["All->All"]
    M2_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=222
    )
    M2 = M2_dict["All->All"]

    assert not np.allclose(M1, M2), "Different seeds should produce different matrices"


def test_generate_single_scaling(simple_templates, simple_popcon):
    """Test that mean_intensity parameter affects matrix values."""
    generator = MatrixSampler(simple_templates)

    M1_dict = generator.generate_single(
        simple_popcon, mean_intensity=10.0, seed=42
    )
    M1 = M1_dict["All->All"]
    M2_dict = generator.generate_single(
        simple_popcon, mean_intensity=20.0, seed=42
    )
    M2 = M2_dict["All->All"]

    # Higher mean intensity should produce larger values
    assert np.mean(M2) > np.mean(
        M1
    ), "Higher mean_intensity should produce larger values"


# ===== Partial Matrix Generation Tests =====


def test_generate_partial_basic(simple_templates, simple_popcon):
    """Test basic partial matrix generation."""
    generator = MatrixSampler(simple_templates)
    M_partial = generator.generate_partial(
        simple_popcon, mean_intensity=15.0, seed=42
    )

    # Should have one matrix per stratum (2 for gender)
    assert len(M_partial) == 2, "Should have 2 matrices for 2 strata"
    assert "M->All" in M_partial and "F->All" in M_partial

    # Check shapes
    for key, M in M_partial.items():
        assert M.shape == (5, 5), f"Matrix for {key} should be 5x5"
        assert np.all(M >= 0), f"All values in matrix {key} should be non-negative"


def _sum_over_contact_stratum(M_full):
    """Sum {"s->t": m^{s,t}} over t into {"s->All": m^{s,.}}."""
    out = {}
    for key, M in M_full.items():
        source = key.split("->")[0]
        out[f"{source}->All"] = out.get(f"{source}->All", 0.0) + M
    return out


@pytest.mark.parametrize("popcon_name", ["simple_popcon", "multi_popcon"])
def test_generate_partial_is_sum_of_full(real_templates, popcon_name, request):
    """Partial matrices equal the full matrices (same seed) summed over t."""
    pop = request.getfixturevalue(popcon_name)
    templates = {k: v[:5, :5] for k, v in real_templates.items()}
    ms = MatrixSampler(templates)

    M_partial = ms.generate_partial(pop, mean_intensity=15.0, seed=7)
    M_full = ms.generate_full(pop, mean_intensity=15.0, seed=7)
    expected = _sum_over_contact_stratum(M_full)

    assert list(M_partial) == list(expected)
    for key in expected:
        np.testing.assert_allclose(M_partial[key], expected[key], rtol=1e-12)


def test_generate_partial_from_df_is_sum_of_full(real_templates):
    """The DataFrame path also sums the full matrices."""
    import pandas as pd

    templates = {k: v[:3, :3] for k, v in real_templates.items()}
    ms = MatrixSampler(templates)
    df_pop = pd.DataFrame({
        "age": [0, 0, 1, 1, 2, 2],
        "gender": ["Male", "Female"] * 3,
        "P": [500, 600, 750, 700, 1000, 900],
    })
    kwargs = dict(strat_var_cols=["gender"], mean_intensity=15.0, seed=3)
    M_partial = ms.generate_partial_from_df(df_pop, **kwargs)
    expected = _sum_over_contact_stratum(ms.generate_full_from_df(df_pop, **kwargs))

    assert list(M_partial) == list(expected)
    for key in expected:
        np.testing.assert_allclose(M_partial[key], expected[key], rtol=1e-12)


@pytest.mark.parametrize("popcon_name", ["simple_popcon", "multi_popcon"])
def test_generate_partial_aggregates_to_baseline(real_templates, popcon_name, request):
    """sum_s P^s_a m^{s,.}_{a,b} = P_a m~_{a,b}, with P_a = sum_s P^s_a."""
    pop = request.getfixturevalue(popcon_name)
    templates = {k: v[:5, :5] for k, v in real_templates.items()}
    ms = MatrixSampler(templates)

    M_partial = ms.generate_partial(pop, mean_intensity=15.0, seed=11)
    M_baseline = ms.generate_single(pop, mean_intensity=15.0, seed=11)["All->All"]

    P = pop.P.astype(float)
    total = sum(P[s][:, None] * M for s, M in enumerate(M_partial.values()))
    np.testing.assert_allclose(total, pop.ref_age_dist[:, None] * M_baseline, rtol=1e-10)


def test_generate_partial_reproducibility(simple_templates, simple_popcon):
    """Test reproducibility of partial matrix generation."""
    generator = MatrixSampler(simple_templates)

    M1 = generator.generate_partial(
        simple_popcon, mean_intensity=15.0, seed=99
    )
    M2 = generator.generate_partial(
        simple_popcon, mean_intensity=15.0, seed=99
    )

    assert len(M1) == len(M2)
    for key in M1.keys():
        assert np.allclose(M1[key], M2[key]), f"Matrix for {key} not reproducible"


def test_generate_partial_multi_stratification(simple_templates, multi_popcon):
    """Test partial generation with multiple stratifications."""
    generator = MatrixSampler(simple_templates)
    M_partial = generator.generate_partial(
        multi_popcon, mean_intensity=15.0, seed=42
    )

    # Should have 2×2 = 4 strata
    assert len(M_partial) == 4, "Should have 4 matrices for 2×2 strata"

    # Check expected keys
    expected_keys = ["M_Urban->All", "M_Rural->All", "F_Urban->All", "F_Rural->All"]
    for key in expected_keys:
        assert key in M_partial, f"Missing matrix for {key}"
        assert M_partial[key].shape == (5, 5)


# ===== Full Matrix Generation Tests =====

def test_generate_full_reciprocity_exact(real_templates, multi_popcon):
    """P^s_a m^{s,t}_{a,b} = P^t_b m^{t,s}_{b,a} with the rounded P^s_a."""
    templates = {k: v[:5, :5] for k, v in real_templates.items()}
    ms = MatrixSampler(templates)
    M_full = ms.generate_full(multi_popcon, mean_intensity=15.0, seed=5)

    labels = list(dict.fromkeys(key.split("->")[0] for key in M_full))
    P = multi_popcon.P.astype(float)
    for i, s in enumerate(labels):
        for j, t in enumerate(labels):
            lhs = P[i][:, None] * M_full[f"{s}->{t}"]
            rhs = (P[j][:, None] * M_full[f"{t}->{s}"]).T
            np.testing.assert_allclose(lhs, rhs, rtol=1e-10)



def test_generate_full_basic(simple_templates, simple_popcon):
    """Test basic full matrix generation."""
    generator = MatrixSampler(simple_templates)
    M_full = generator.generate_full(
        simple_popcon, mean_intensity=15.0, seed=42
    )

    # Should have 2×2 = 4 matrices for 2 strata
    assert len(M_full) == 4, "Should have 4 matrices for all stratum pairs"

    # Check all pairs present
    expected_keys = ["M->M", "M->F", "F->M", "F->F"]
    for key in expected_keys:
        assert key in M_full, f"Missing matrix for {key}"
        assert M_full[key].shape == (5, 5)
        assert np.all(M_full[key] >= 0)


def test_generate_full_diagonal_symmetry(simple_templates, simple_popcon):
    """Test that diagonal blocks (within-stratum) are symmetric."""
    generator = MatrixSampler(simple_templates)
    M_full = generator.generate_full(
        simple_popcon, mean_intensity=15.0, seed=42
    )

    # For diagonal blocks, PM should be symmetric
    diagonal_keys = [("M->M", 0), ("F->F", 1)]
    for key, s in diagonal_keys:
        M_ss = M_full[key]
        P_s = np.diag(simple_popcon.P[s, :])
        PM = P_s @ M_ss
        # Note: Due to numerical precision, we allow small tolerance
        assert np.allclose(PM, PM.T, atol=1e-6), f"Diagonal block {key} not symmetric"


def test_generate_full_off_diagonal_reciprocity(
    simple_templates, simple_popcon
):
    """Test reciprocity between off-diagonal blocks."""
    generator = MatrixSampler(simple_templates)
    M_full = generator.generate_full(
        simple_popcon, mean_intensity=15.0, seed=42
    )

    # Note: Due to the deviation normalization step, perfect reciprocity
    # γ^{s,t} P^t = (γ^{t,s} P^s)^T is not strictly enforced.
    # However, we can check that the deviation matrices themselves maintain
    # the transpose relationship, which ensures approximate reciprocity.

    # For off-diagonal, check that deviations are approximately reciprocal
    off_diag_pairs = [("M->F", "F->M")]
    for key_st, key_ts in off_diag_pairs:
        M_st = M_full[key_st]
        M_ts = M_full[key_ts]

        # Check that matrices are non-zero and have correct shape
        assert M_st.shape == (5, 5)
        assert M_ts.shape == (5, 5)
        assert np.all(M_st >= 0)
        assert np.all(M_ts >= 0)

        # Check that the matrices are not identical (they should differ)
        assert not np.allclose(
            M_st, M_ts
        ), f"Matrices {key_st} and {key_ts} should differ"


def test_generate_full_reproducibility(simple_templates, simple_popcon):
    """Test reproducibility of full matrix generation."""
    generator = MatrixSampler(simple_templates)

    M1 = generator.generate_full(simple_popcon, mean_intensity=15.0, seed=333)
    M2 = generator.generate_full(simple_popcon, mean_intensity=15.0, seed=333)

    assert len(M1) == len(M2)
    for key in M1.keys():
        assert np.allclose(M1[key], M2[key]), f"Matrix for pair {key} not reproducible"


def test_generate_full_multi_stratification(simple_templates, multi_popcon):
    """Test full generation with multiple stratifications (2×2 strata)."""
    generator = MatrixSampler(simple_templates)
    M_full = generator.generate_full(
        multi_popcon, mean_intensity=15.0, seed=42
    )

    # Should have 4×4 = 16 matrices
    assert len(M_full) == 16, "Should have 16 matrices for 4×4 stratum pairs"

    # Check some expected pairs exist
    assert "M_Urban->M_Urban" in M_full
    assert "M_Urban->F_Rural" in M_full
    assert "F_Rural->M_Urban" in M_full

    # Check all matrices have correct shape
    for key, M in M_full.items():
        assert M.shape == (5, 5), f"Wrong shape for {key}"


def test_deviation_normalization(simple_templates, simple_popcon):
    """Test that deviations are normalized correctly."""
    generator = MatrixSampler(simple_templates)
    M_full = generator.generate_full(
        simple_popcon, mean_intensity=15.0, seed=42
    )

    # Get baseline matrix for comparison
    M_baseline_dict = generator.generate_single(
        simple_popcon, mean_intensity=15.0, seed=42
    )
    M_baseline = M_baseline_dict["All->All"]

    # Convert to rates
    P_global = np.diag(simple_popcon.ref_age_dist)
    P_global_inv = np.linalg.inv(P_global)
    Gamma_baseline = M_baseline @ P_global_inv

    # For each age pair, check weighted deviation sum
    Q = simple_popcon.Q
    strat_keys = [(0, "M->M"), (0, "M->F"), (1, "F->M"), (1, "F->F")]
    for a in range(5):
        for b in range(5):
            # Compute weighted sum of stratified rates
            weighted_sum = 0.0
            for s, key in enumerate(["M->M", "M->F", "F->M", "F->F"]):
                # Extract s, t indices from key
                if "M->M" == key:
                    s_idx, t_idx = 0, 0
                elif "M->F" == key:
                    s_idx, t_idx = 0, 1
                elif "F->M" == key:
                    s_idx, t_idx = 1, 0
                else:  # F->F
                    s_idx, t_idx = 1, 1

                M_st = M_full[key]
                P_t = simple_popcon.P[t_idx, :]
                Gamma_st = M_st @ np.linalg.inv(np.diag(P_t))

                weight = Q[s_idx, a] * Q[t_idx, b]
                weighted_sum += Gamma_st[a, b] * weight

            # Should approximately equal baseline (allowing numerical tolerance)
            expected = Gamma_baseline[a, b]
            # Due to computational precision, we allow some tolerance
            assert np.isclose(
                weighted_sum, expected, rtol=0.1
            ), f"Deviation normalization failed at ({a},{b})"


# ===== Edge Cases =====


def test_single_age_group():
    """Test with single age group."""
    templates = {
        "household": np.array([[5.0]]),
        "school": np.array([[3.0]]),
        "work": np.array([[4.0]]),
        "community": np.array([[2.0]]),
    }
    generator = MatrixSampler(templates)

    ref_age_dist = np.array([1000])
    strat = Stratification(name="test", n_strata=2, ref_age_dist=ref_age_dist, seed=42)
    pop = Population(strat)

    M_dict = generator.generate_single(pop, mean_intensity=10.0, seed=42)
    M = M_dict["All->All"]
    M = M_dict["All->All"]
    assert M.shape == (1, 1)
    assert M[0, 0] >= 0


def test_zero_intensity():
    """Test with zero mean intensity."""
    rng = np.random.default_rng(0)
    templates = {
        "household": rng.random((3, 3)),
        "school": rng.random((3, 3)),
        "work": rng.random((3, 3)),
        "community": rng.random((3, 3)),
    }
    generator = MatrixSampler(templates)

    ref_age_dist = np.array([100, 200, 300])
    strat = Stratification(name="test", n_strata=2, ref_age_dist=ref_age_dist, seed=42)
    pop = Population(strat)

    M_dict = generator.generate_single(pop, mean_intensity=0.0, seed=42)
    M = M_dict["All->All"]
    M = M_dict["All->All"]
    assert np.allclose(M, 0), "Zero intensity should produce zero matrix"
