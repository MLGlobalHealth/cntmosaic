import numpy as np
import pandas as pd
import pytest

from cntmosaic.datasets import load_template_patterns
from cntmosaic.sim import FullStratifier, MatrixSampler

N_AGES = 12
LABELS = ["A", "B", "C"]


@pytest.fixture(scope="module")
def sampler():
    templates = load_template_patterns("United_States", smooth=True)
    return MatrixSampler({k: m[20 : 20 + N_AGES, 20 : 20 + N_AGES] for k, m in templates.items()})


@pytest.fixture(scope="module")
def df_pop():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        [
            {"age": a, "grp": g, "P": rng.uniform(500, 2000)}
            for a in range(N_AGES)
            for g in LABELS
        ]
    )


@pytest.fixture(scope="module")
def partial(sampler, df_pop):
    return sampler.generate_partial_from_df(df_pop, strat_var_cols=["grp"], seed=1)


def population(df_pop, labels=LABELS):
    return np.stack(
        [df_pop.loc[df_pop.grp == k].sort_values("age")["P"].to_numpy(float) for k in labels]
    )


def table(fs, pop):
    """X[s, t, a, b] = P^s_a m^{s,t}_{a,b}."""
    K = len(fs.labels_)
    m = np.stack(
        [
            np.stack([fs.matrices_full_[f"{s}->{t}"] for t in fs.labels_])
            for s in fs.labels_
        ]
    )
    return m * pop.reshape(K, 1, -1, 1)


class TestStructure:
    def test_keys_match_generate_full(self, sampler, df_pop, partial):
        fs = FullStratifier(partial, df_pop, strat_var_cols=["grp"]).fit()
        full = sampler.generate_full_from_df(df_pop, strat_var_cols=["grp"], seed=1)
        assert list(fs.matrices_full_) == list(full)
        assert fs.labels_ == LABELS
        assert fs.eta_.shape == (3, N_AGES, N_AGES)
        assert fs.q_gupta_.shape == fs.q_newman_.shape == (N_AGES, N_AGES)
        assert fs.converged_.all()

    @pytest.mark.parametrize("psi", [None, [2.0, 0.5, 1.5]])
    def test_margins_and_reciprocity(self, df_pop, partial, psi):
        fs = FullStratifier(partial, df_pop, psi=psi, strat_var_cols=["grp"]).fit()
        for s in LABELS:
            summed = sum(fs.matrices_full_[f"{s}->{t}"] for t in LABELS)
            np.testing.assert_allclose(summed, partial[f"{s}->All"], rtol=1e-10)
        x = table(fs, population(df_pop))
        # Reciprocity: X[s, t, a, b] = X[t, s, b, a]; same-age tables are symmetric.
        np.testing.assert_allclose(x, x.transpose(1, 0, 3, 2), rtol=1e-10)
        same_age = x[:, :, np.arange(N_AGES), np.arange(N_AGES)]
        # Exact inside the class; m = x / P then m * P adds rounding here.
        np.testing.assert_allclose(same_age, same_age.transpose(1, 0, 2), rtol=1e-14)

    def test_generate_full_returns_copies(self, df_pop, partial):
        fs = FullStratifier(partial, df_pop, strat_var_cols=["grp"]).fit()
        out = fs.generate_full()
        out["A->A"][0, 0] = -1.0
        assert fs.matrices_full_["A->A"][0, 0] > 0

    def test_two_stratification_variables(self, sampler):
        rng = np.random.default_rng(3)
        df = pd.DataFrame(
            [
                {"age": a, "sex": s, "grp": g, "P": rng.uniform(500, 2000)}
                for a in range(N_AGES)
                for s in ["F", "M"]
                for g in ["X", "Y"]
            ]
        )
        partial = sampler.generate_partial_from_df(df, strat_var_cols=["sex", "grp"], seed=2)
        psi = {"F_X": 2.0, "F_Y": 1.0, "M_X": 0.5, "M_Y": 3.0}
        fs = FullStratifier(partial, df, psi=psi, strat_var_cols=["sex", "grp"]).fit()
        full = sampler.generate_full_from_df(df, strat_var_cols=["sex", "grp"], seed=2)
        assert list(fs.matrices_full_) == list(full)
        np.testing.assert_array_equal(fs.psi_, [2.0, 1.0, 0.5, 3.0])
        for s in fs.labels_:
            summed = sum(fs.matrices_full_[f"{s}->{t}"] for t in fs.labels_)
            np.testing.assert_allclose(summed, partial[f"{s}->All"], rtol=1e-10)


class TestAssortativity:
    def test_psi_one_is_proportionate_mixing(self, df_pop, partial):
        fs = FullStratifier(partial, df_pop, strat_var_cols=["grp"]).fit()
        pop = population(df_pop)
        z = np.stack([pop[i][:, None] * partial[f"{k}->All"] for i, k in enumerate(LABELS)])
        n = z.sum(0)
        for i, s in enumerate(LABELS):
            for j, t in enumerate(LABELS):
                expected = z[i] * z[j].T / n / pop[i][:, None]
                np.testing.assert_allclose(fs.matrices_full_[f"{s}->{t}"], expected, rtol=1e-10)
        np.testing.assert_allclose(fs.q_newman_, 0.0, atol=1e-12)
        np.testing.assert_allclose(fs.q_gupta_, 0.0, atol=1e-12)

    @pytest.mark.parametrize("value, sign", [(3.0, 1), (0.3, -1)])
    def test_direction(self, df_pop, partial, value, sign):
        base = FullStratifier(partial, df_pop, strat_var_cols=["grp"]).fit()
        fs = FullStratifier(partial, df_pop, psi=[value] * 3, strat_var_cols=["grp"]).fit()
        assert np.all(sign * (fs.eta_ - base.eta_) > 0)
        assert np.all(sign * (fs.q_gupta_ - base.q_gupta_) > 0)
        assert np.all(sign * (fs.q_newman_ - base.q_newman_) > 0)

    def test_dict_and_array_psi_agree(self, df_pop, partial):
        a = FullStratifier(partial, df_pop, psi=[2.0, 1.0, 0.5], strat_var_cols=["grp"]).fit()
        d = FullStratifier(
            partial, df_pop, psi={"C": 0.5, "A": 2.0, "B": 1.0}, strat_var_cols=["grp"]
        ).fit()
        for k in a.matrices_full_:
            np.testing.assert_array_equal(a.matrices_full_[k], d.matrices_full_[k])


class TestValidation:
    @pytest.mark.parametrize(
        "psi, match",
        [
            ([1.0, 2.0], "shape"),
            ([1.0, 0.0, 2.0], "positive"),
            ([1.0, np.nan, 2.0], "positive"),
            ({"A": 1.0, "B": 2.0}, "one entry per stratum"),
            ({"A": 1.0, "B": 2.0, "D": 1.0}, "one entry per stratum"),
        ],
    )
    def test_bad_psi(self, df_pop, partial, psi, match):
        with pytest.raises(ValueError, match=match):
            FullStratifier(partial, df_pop, psi=psi, strat_var_cols=["grp"])

    def test_keys_do_not_match(self, df_pop, partial):
        bad = {k: v for k, v in partial.items() if k != "C->All"}
        with pytest.raises(ValueError, match="Keys"):
            FullStratifier(bad, df_pop, strat_var_cols=["grp"])

    def test_wrong_shape(self, df_pop, partial):
        bad = {k: v[:-1, :-1] for k, v in partial.items()}
        with pytest.raises(ValueError, match="shape"):
            FullStratifier(bad, df_pop, strat_var_cols=["grp"])

    def test_zero_population(self, df_pop, partial):
        df = df_pop.copy()
        df.loc[0, "P"] = 0.0
        with pytest.raises(ValueError, match="population"):
            FullStratifier(partial, df, strat_var_cols=["grp"])

    def test_reciprocity_violation(self, df_pop, partial):
        bad = dict(partial)
        bad["A->All"] = partial["A->All"] * np.linspace(1.0, 1.1, N_AGES)[None, :]
        with pytest.raises(ValueError, match="reciprocity"):
            FullStratifier(bad, df_pop, strat_var_cols=["grp"])

    def test_single_stratum(self, sampler, df_pop):
        df = df_pop[df_pop.grp == "A"]
        partial = sampler.generate_partial_from_df(df, strat_var_cols=["grp"], seed=1)
        with pytest.raises(ValueError, match="two strata"):
            FullStratifier(partial, df, strat_var_cols=["grp"])

    def test_attributes_before_fit(self, df_pop, partial):
        fs = FullStratifier(partial, df_pop, strat_var_cols=["grp"])
        with pytest.raises(AttributeError):
            fs.matrices_full_
        with pytest.raises(AttributeError):
            fs.generate_full()
