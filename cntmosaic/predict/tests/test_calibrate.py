import warnings

import jax
import numpy as np
import pandas as pd
import pytest

import cntmosaic.predict._Predictor as predictor_module
from cntmosaic.predict import Predictor, assortativity_measures

S, A = 4, 5


def make_z(strata, seed=0, concentration=5.0, same_draws=False):
    """Reciprocal margins: a symmetric total split across strata at random."""
    rng = np.random.default_rng(seed)
    n = 1 if same_draws else S
    U = rng.uniform(1.0, 2.0, size=(n, A, A))
    T = U + U.swapaxes(1, 2)
    shares = rng.dirichlet(np.full(len(strata), concentration), size=(n, A, A))
    z = {k: T * shares[..., i] for i, k in enumerate(strata)}
    return {k: np.repeat(v, S, axis=0) for k, v in z.items()} if same_draws else z


@pytest.fixture
def make_predictor(monkeypatch):
    """Predictor on given z-marginals, with unit populations (counts = intensities)."""

    def build(z):
        strata = list(z)
        monkeypatch.setattr(
            predictor_module, "_compute_P_sa", lambda dl: {k: np.ones(A) for k in strata}
        )
        p = object.__new__(Predictor)
        p.summariser, p.dataloader = None, None
        p._z_marg, p._calibration = z, None
        return p

    return build


def stack(pred, strata):
    """X[s, a, b, k, l] from a prediction dictionary."""
    return np.stack(
        [np.stack([pred[f"{k}->{l}"] for l in strata], -1) for k in strata], -2
    )


class TestPerDraw:
    @pytest.mark.parametrize("strata, psi", [("abc", [3.0, 1.0, 0.5]), ("abcd", [2.0, 4.0, 1.0, 0.3])])
    def test_diagonal_margins_and_q(self, make_predictor, strata, psi):
        z = make_z(list(strata))
        p = make_predictor(z).calibrate(psi, progress=False)
        assert p.per_draw_ and p.eta_.shape == (S, len(strata), A, A)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no diagonal may need adjusting
            pred = p.predict_full_matrices(jax.random.key(0), num_warmup=20, progress=False)
        # The sampler runs in float32, hence the tolerances (as in test_predict.py).
        X = stack(pred, list(strata))  # (S, A, A, K, K)
        Z = np.stack([z[k] for k in strata], -1)  # (S, A, A, K)
        np.testing.assert_allclose(X.sum(-1), Z, rtol=1e-4)
        diag = np.diagonal(X, axis1=-2, axis2=-1)
        np.testing.assert_allclose(diag, np.moveaxis(p.eta_, 1, -1) * Z, rtol=1e-4)
        np.testing.assert_allclose(diag, np.moveaxis(p.diagonal_, 1, -1), rtol=1e-4)
        measures = assortativity_measures(X)
        np.testing.assert_allclose(measures.q_gupta, p.q_gupta_, atol=1e-4)
        np.testing.assert_allclose(measures.q_newman, p.q_newman_, atol=1e-4)

    def test_psi_one_is_proportionate_diagonal(self, make_predictor):
        z = make_z(list("abc"))
        p = make_predictor(z).calibrate({"a": 1, "b": 1, "c": 1}, progress=False)
        Z = np.stack([z[k] for k in "abc"], 1)  # (S, K, A, A)
        expected = Z.swapaxes(2, 3) / Z.sum(1, keepdims=True)  # eta = c_k / N
        np.testing.assert_allclose(p.eta_, expected, rtol=1e-8)
        np.testing.assert_allclose(p.q_gupta_, 0.0, atol=1e-10)

    def test_chunks_give_same_calibration(self, make_predictor):
        z = make_z(list("abc"))
        one = make_predictor(z).calibrate([2.0, 1.0, 0.5], chunk_size=None, progress=False)
        two = make_predictor(z).calibrate([2.0, 1.0, 0.5], chunk_size=3, progress=False)
        np.testing.assert_allclose(one.eta_, two.eta_, rtol=1e-12)


class TestCompressed:
    def test_identical_draws_match_per_draw(self, make_predictor):
        z = make_z(list("abc"), same_draws=True)
        per_draw = make_predictor(z).calibrate([3.0, 1.0, 0.5], progress=False)
        compressed = make_predictor(z).calibrate([3.0, 1.0, 0.5], per_draw=False)
        assert not compressed.per_draw_
        assert compressed.eta_.shape == (3, A, A)
        assert compressed.n_adjusted_ == 0
        np.testing.assert_allclose(compressed.eta_, per_draw.eta_[0], rtol=1e-10)
        np.testing.assert_allclose(compressed.q_gupta_, per_draw.q_gupta_, rtol=1e-8)

    def test_infeasible_draws_are_adjusted(self, make_predictor):
        # Shares vary strongly between draws, so the diagonal implied by the mean
        # margins is infeasible for many draws.  (Much more extreme shares can
        # pass the float64 check but fail the sampler's float32 check.)
        z = make_z(list("abc"), concentration=2.0)
        with pytest.warns(UserWarning, match="infeasible"):
            p = make_predictor(z).calibrate([5.0, 5.0, 5.0], per_draw=False)
        assert p.n_adjusted_ > 0
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # adjusted diagonals are feasible
            pred = p.predict_full_matrices(jax.random.key(1), num_warmup=5, progress=False)
        X = stack(pred, list("abc"))
        Z = np.stack([z[k] for k in "abc"], -1)
        np.testing.assert_allclose(X.sum(-1), Z, rtol=1e-4)  # float32 sampler
        # Q of the sampled tables is that of the adjusted diagonal
        np.testing.assert_allclose(assortativity_measures(X).q_gupta, p.q_gupta_, atol=1e-4)


class TestTwoStrata:
    def test_returns_calibrated_tables(self, make_predictor):
        z = make_z(["m", "f"])
        p = make_predictor(z).calibrate([3.0, 1.0], per_draw=False, progress=False)
        assert p.per_draw_
        first = stack(p.predict_full_matrices(jax.random.key(0), progress=False), ["m", "f"])
        second = stack(p.predict_full_matrices(jax.random.key(1), progress=False), ["m", "f"])
        np.testing.assert_array_equal(first, second)  # no sampling
        Z = np.stack([z[k] for k in "mf"], -1)
        np.testing.assert_allclose(first.sum(-1), Z, rtol=1e-8)
        odds = first[..., 0, 0] * first[..., 1, 1] / (first[..., 0, 1] * first[..., 1, 0])
        np.testing.assert_allclose(odds, 3.0, rtol=1e-6)


class TestStateAndValidation:
    @pytest.mark.parametrize(
        "psi, match",
        [
            ({"a": 1.0, "b": 2.0}, "one entry per stratum"),
            ({"a": 1.0, "b": 2.0, "c": 1.0, "d": 1.0}, "one entry per stratum"),
            ([1.0, 2.0], "shape"),
            ([1.0, 0.0, 2.0], "positive"),
            ([1.0, np.inf, 2.0], "positive"),
        ],
    )
    def test_bad_psi(self, make_predictor, psi, match):
        with pytest.raises(ValueError, match=match):
            make_predictor(make_z(list("abc"))).calibrate(psi, progress=False)

    def test_reset_and_clear_cache(self, make_predictor):
        p = make_predictor(make_z(list("abc"))).calibrate([2.0, 1.0, 1.0], progress=False)
        p.reset_calibration()
        with pytest.raises(AttributeError):
            p.eta_
        p.calibrate([2.0, 1.0, 1.0], progress=False)
        z = p._z_marg
        p.clear_cache()
        assert p._calibration is None
        p._z_marg = z  # avoid recomputing from the (stub) summariser
        with pytest.raises(AttributeError):
            p.q_gupta_

    def test_assortativity_argument_removed(self, make_predictor):
        p = make_predictor(make_z(list("abc")))
        with pytest.raises(TypeError):
            p.predict_full_matrices(jax.random.key(0), assortativity={"a": 0.3})

    def test_info(self, make_predictor, capsys):
        p = make_predictor(make_z(list("abc")))
        before = p.info()
        assert isinstance(before, pd.DataFrame)
        assert "Not calibrated" in capsys.readouterr().out
        # Each table is proportionate (Q = 0), but their sum over age pairs is not.
        Z = np.stack([p._z_marg[k] for k in "abc"], -1)  # (S, A, A, K)
        total = (Z[..., :, None] * Z.swapaxes(1, 2)[..., None, :] / Z.sum(-1)[..., None, None])
        expected = assortativity_measures(total.sum((1, 2)))
        np.testing.assert_allclose(before.loc["Gupta's Q", "mean"], expected.q_gupta.mean())
        np.testing.assert_allclose(before.loc["Newman's Q", "mean"], expected.q_newman.mean())
        p.calibrate([3.0, 3.0, 3.0], progress=False)
        after = p.info(verbose=False)
        assert capsys.readouterr().out == ""
        assert after.loc["Gupta's Q", "mean"] > 0.0
        assert list(after.columns) == ["mean", "lower", "upper"]
        assert {"eta[a]", "rho[c]"} <= set(after.index)
