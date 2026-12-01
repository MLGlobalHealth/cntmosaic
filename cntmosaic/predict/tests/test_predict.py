import warnings

import jax
import numpy as np
import pytest

from cntmosaic.predict import counts_to_intensities, sample_full_counts

STRATA = ["a", "b", "c"]
S, A, K = 3, 5, len(STRATA)


def make_z_marginals(seed=0, concentration=1.0):
    """Reciprocal margins: a symmetric total T_ab split across strata at random."""
    rng = np.random.default_rng(seed)
    U = rng.uniform(1.0, 2.0, size=(S, A, A))
    T = U + U.swapaxes(1, 2)
    shares = rng.dirichlet(np.full(K, concentration), size=(S, A, A))  # (S, A, A, K)
    return {k: T * shares[..., i] for i, k in enumerate(STRATA)}


def stack_counts(counts):
    """Stack a counts dictionary into X[s, k, l, a, b]."""
    return np.stack([np.stack([counts[f"{k}->{l}"] for l in STRATA], 1) for k in STRATA], 1)


@pytest.fixture(scope="module", params=["swap", "hit_and_run"])
def sampler(request):
    """Run the tests with both samplers."""
    return request.param


@pytest.fixture(scope="module")
def z_marg():
    return make_z_marginals()


@pytest.fixture(scope="module")
def X(z_marg, sampler):
    return stack_counts(
        sample_full_counts(z_marg, jax.random.key(0), num_warmup=50, sampler=sampler)
    )


def test_shapes(z_marg, sampler):
    counts = sample_full_counts(z_marg, jax.random.key(0), num_warmup=5, sampler=sampler)
    assert set(counts) == {f"{k}->{l}" for k in STRATA for l in STRATA}
    assert all(v.shape == (S, A, A) for v in counts.values())


def test_margins(X, z_marg):
    Z = np.stack([z_marg[k] for k in STRATA], 1)  # (S, K, A, A)
    # Row sums over target strata give z^k_ab; column sums over source strata give z^l_ba.
    np.testing.assert_allclose(X.sum(2), Z, rtol=1e-4)
    np.testing.assert_allclose(X.sum(1), Z.swapaxes(2, 3), rtol=1e-4)


def test_reciprocity(X):
    # X^{kl}_ab = X^{lk}_ba, including the diagonal a = b.
    np.testing.assert_allclose(X, X.transpose(0, 2, 1, 4, 3), rtol=1e-6)


def test_non_negative(X):
    assert np.all(X >= -1e-6 * X.max())


def test_unequal_totals_are_reconciled(z_marg, sampler):
    tilt = np.triu(np.full((A, A), 1.1)) + np.tril(np.ones((A, A)), -1)
    z_tilted = {k: v * tilt for k, v in z_marg.items()}
    with pytest.warns(UserWarning, match="rescaled to their average"):
        counts = sample_full_counts(
            z_tilted, jax.random.key(1), num_warmup=5, sampler=sampler
        )
    X = stack_counts(counts)
    np.testing.assert_allclose(X, X.transpose(0, 2, 1, 4, 3), rtol=1e-6)
    assert np.all(X >= -1e-6 * X.max())


def test_counts_to_intensities():
    counts = {"a->b": np.ones((2, 3, 3))}
    P_sa = {"a": np.array([2.0, 0.0, 4.0])}
    m = counts_to_intensities(counts, P_sa)["a->b"]
    np.testing.assert_allclose(m[:, 0], 0.5)
    np.testing.assert_allclose(m[:, 1], 0.0)
    np.testing.assert_allclose(m[:, 2], 0.25)


class TestFixedDiagonal:
    @pytest.fixture(scope="class")
    def z_even(self):
        # Shares close to 1/3, so a diagonal of about 0.3 z is feasible everywhere.
        return make_z_marginals(concentration=50.0)

    @pytest.fixture(scope="class")
    def delta(self, z_even):
        fractions = {"a": np.random.default_rng(1).uniform(0.3, 0.4, size=(A, A)), "b": 0.35, "c": 0.3}
        return {k: fractions[k] * z_even[k] for k in STRATA}

    @pytest.fixture(scope="class")
    def X_fixed(self, z_even, delta, sampler):
        return stack_counts(
            sample_full_counts(
                z_even, jax.random.key(2), num_warmup=50, sampler=sampler,
                diagonal=delta, progress=False,
            )
        )

    def test_fixed_diagonal_on_sampled_side(self, X_fixed, delta):
        a, b = np.tril_indices(A)  # respondent age a >= contact age b
        for i, k in enumerate(STRATA):
            np.testing.assert_allclose(X_fixed[:, i, i][:, a, b], delta[k][:, a, b], rtol=1e-5)

    def test_other_side_follows_by_reciprocity(self, X_fixed, delta):
        a, b = np.triu_indices(A, k=1)  # a < b: given values are ignored
        np.testing.assert_allclose(X_fixed[:, 0, 0][:, a, b], delta["a"][:, b, a], rtol=1e-5)

    def test_margins_reciprocity_non_negative(self, X_fixed, z_even):
        Z = np.stack([z_even[k] for k in STRATA], 1)
        np.testing.assert_allclose(X_fixed.sum(2), Z, rtol=1e-4)
        np.testing.assert_allclose(X_fixed.sum(1), Z.swapaxes(2, 3), rtol=1e-4)
        np.testing.assert_allclose(X_fixed, X_fixed.transpose(0, 2, 1, 4, 3), rtol=1e-6)
        assert np.all(X_fixed >= -1e-6 * X_fixed.max())

    def test_common_to_all_draws(self, z_even):
        # An (A, A) diagonal is used for every draw.
        delta = {k: 0.3 * z_even[k].mean(0) for k in STRATA}
        X = stack_counts(
            sample_full_counts(z_even, jax.random.key(6), num_warmup=5, diagonal=delta, progress=False)
        )
        a, b = np.tril_indices(A)
        np.testing.assert_allclose(
            X[:, 1, 1][:, a, b], np.broadcast_to(delta["b"], (S, A, A))[:, a, b], rtol=1e-5
        )

    def test_infeasible_diagonal_raises(self, z_marg):
        with pytest.raises(ValueError):
            sample_full_counts(
                z_marg, jax.random.key(3), num_warmup=5, progress=False,
                diagonal={k: 0.99 * z_marg[k] for k in STRATA},
            )

    @pytest.mark.parametrize(
        "diagonal, match",
        [
            ({"a": 0.1, "b": 0.1}, "every stratum"),
            ({"a": 0.1, "b": 0.1, "c": 0.1, "x": 0.1}, "every stratum"),
            ({"a": -0.1, "b": 0.1, "c": 0.1}, "non-negative"),
            ({"a": np.full((A + 1, A), 0.1), "b": 0.1, "c": 0.1}, "broadcastable"),
        ],
    )
    def test_invalid_diagonal_raises(self, z_marg, diagonal, match):
        with pytest.raises(ValueError, match=match):
            sample_full_counts(z_marg, jax.random.key(4), num_warmup=1, diagonal=diagonal, progress=False)

    def test_two_strata_raise(self):
        z = make_z_marginals()
        z2 = {"a": z["a"], "b": z["b"] + z["c"]}
        with pytest.raises(ValueError, match="two strata"):
            sample_full_counts(
                z2, jax.random.key(5), num_warmup=1, diagonal={"a": 0.1, "b": 0.1}, progress=False
            )

    def test_assortativity_argument_removed(self, z_marg):
        with pytest.raises(TypeError):
            sample_full_counts(z_marg, jax.random.key(0), assortativity={"a": 0.3})


def test_unknown_sampler_raises(z_marg):
    with pytest.raises(ValueError, match="sampler must be one of"):
        sample_full_counts(z_marg, jax.random.key(7), sampler="gibbs")


class TestChunks:
    def test_chunked_margins_and_reproducible(self, z_marg, sampler):
        kwargs = dict(num_warmup=5, sampler=sampler, chunk_size=2, progress=False)
        first = stack_counts(sample_full_counts(z_marg, jax.random.key(3), **kwargs))
        second = stack_counts(sample_full_counts(z_marg, jax.random.key(3), **kwargs))
        np.testing.assert_array_equal(first, second)
        Z = np.stack([z_marg[k] for k in STRATA], 1)
        np.testing.assert_allclose(first.sum(2), Z, rtol=1e-4)
        np.testing.assert_allclose(first, first.transpose(0, 2, 1, 4, 3), rtol=1e-6)

    def test_chunked_fixed_diagonal(self):
        z = make_z_marginals(concentration=50.0)
        delta = {k: f * z[k] for k, f in zip(STRATA, (0.35, 0.35, 0.3))}
        X = stack_counts(
            sample_full_counts(
                z, jax.random.key(4), num_warmup=5, diagonal=delta,
                chunk_size=1, progress=False,
            )
        )
        a, b = np.tril_indices(A)
        for i, k in enumerate(STRATA):
            np.testing.assert_allclose(X[:, i, i][:, a, b], delta[k][:, a, b], rtol=1e-4)

    def test_invalid_chunk_size(self, z_marg):
        with pytest.raises(ValueError, match="chunk_size"):
            sample_full_counts(z_marg, jax.random.key(0), chunk_size=0, progress=False)
