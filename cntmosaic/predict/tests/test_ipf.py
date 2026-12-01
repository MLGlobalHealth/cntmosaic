import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cntmosaic.predict import IPF, ipf_factors

R = jnp.array([0.1, 0.2, 0.3, 0.4])
C = jnp.array([0.4, 0.3, 0.2, 0.1])
INIT = jnp.array(
    [
        [3.0, 1.0, 0.5, 2.0],
        [1.0, 4.0, 1.0, 0.2],
        [0.5, 1.0, 2.0, 1.0],
        [2.0, 0.2, 1.0, 5.0],
    ]
)
RTOL = 1e-5  # float32


class TestFit:
    def test_matches_margins(self):
        ipf = IPF(R, C, INIT).fit()
        assert ipf.converged_
        assert ipf.n_iter_ >= 1
        np.testing.assert_allclose(ipf.result_.sum(1), R, rtol=RTOL)
        np.testing.assert_allclose(ipf.result_.sum(0), C, rtol=RTOL)
        assert jnp.all(ipf.result_ > 0)

    def test_default_init_gives_independence_table(self):
        ipf = IPF(R, C).fit()
        np.testing.assert_allclose(ipf.result_, jnp.outer(R, C) / R.sum(), rtol=RTOL)

    def test_result_is_scaled_init(self):
        ipf = IPF(R, C, INIT).fit()
        scaled = jnp.diag(ipf.row_factors_) @ INIT @ jnp.diag(ipf.col_factors_)
        np.testing.assert_allclose(ipf.result_, scaled, rtol=RTOL)

    def test_rectangular(self):
        r = jnp.array([2.0, 5.0, 3.0])
        c = jnp.array([1.0, 2.0, 3.0, 2.5, 1.5])
        init = jnp.arange(1.0, 16.0).reshape(3, 5)
        ipf = IPF(r, c, init).fit()
        assert ipf.result_.shape == (3, 5)
        np.testing.assert_allclose(ipf.result_.sum(1), r, rtol=RTOL)
        np.testing.assert_allclose(ipf.result_.sum(0), c, rtol=RTOL)

    def test_large_margins(self):
        scale = 1e6
        small = IPF(R, C, INIT).fit().result_
        large = IPF(R * scale, C * scale, INIT).fit()
        assert large.converged_
        np.testing.assert_allclose(large.result_ / scale, small, rtol=RTOL)


class TestBatched:
    def test_vmap_matches_single_fits(self):
        key_r, key_c = jax.random.split(jax.random.PRNGKey(0))
        rows = jax.random.uniform(key_r, (6, 4), minval=0.01, maxval=1.0)
        cols = jax.random.uniform(key_c, (6, 4), minval=0.01, maxval=1.0)
        cols = cols / cols.sum(1, keepdims=True) * rows.sum(1, keepdims=True)
        tol = 100 * float(jnp.finfo(rows.dtype).eps)

        fit = jax.jit(jax.vmap(ipf_factors, in_axes=(0, 0, None, None, None)))
        batch = fit(rows, cols, INIT, tol, 10_000)

        assert bool(jnp.all(batch.converged))
        for b in range(rows.shape[0]):
            single = IPF(rows[b], cols[b], INIT).fit()
            assert int(batch.n_iter[b]) == single.n_iter_
            np.testing.assert_allclose(batch.row_factors[b], single.row_factors_, rtol=RTOL)
            np.testing.assert_allclose(batch.col_factors[b], single.col_factors_, rtol=RTOL)


class TestValidation:
    @pytest.mark.parametrize("bad", [0.0, -0.1, jnp.nan])
    def test_row_sums_positive(self, bad):
        with pytest.raises(ValueError):
            IPF(R.at[0].set(bad), C)

    @pytest.mark.parametrize("bad", [0.0, -0.1, jnp.inf])
    def test_col_sums_positive(self, bad):
        with pytest.raises(ValueError):
            IPF(R, C.at[0].set(bad))

    @pytest.mark.parametrize("bad", [0.0, -1.0, jnp.nan])
    def test_init_positive(self, bad):
        with pytest.raises(ValueError, match="Initial table"):
            IPF(R, C, INIT.at[1, 2].set(bad))

    def test_init_shape(self):
        with pytest.raises(ValueError, match="shape"):
            IPF(R, C, jnp.ones((4, 3)))

    def test_totals_differ(self):
        with pytest.raises(ValueError, match="same total"):
            IPF(R, C * 2)

    def test_not_one_dimensional(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            IPF(R[None, :], C[None, :])

    @pytest.mark.parametrize("tol", [0.0, -1e-6, float("nan")])
    def test_tol(self, tol):
        with pytest.raises(ValueError, match="tol"):
            IPF(R, C, tol=tol)

    @pytest.mark.parametrize("max_iter", [0, 2.5, True])
    def test_max_iter(self, max_iter):
        with pytest.raises(ValueError, match="max_iter"):
            IPF(R, C, max_iter=max_iter)

    def test_result_before_fit(self):
        with pytest.raises(AttributeError):
            IPF(R, C).result_
