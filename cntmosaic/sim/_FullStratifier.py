"""
Fully-stratified contact matrices with prescribed assortativity.

Builds fully-stratified contact intensities ``m^{s,t}_{a,b}`` from
partially-stratified ones ``m^{s,.}_{a,b}`` (supplement, section D.5).  For
each age pair ``(a, b)`` the expected contacts form a ``K x K`` table
``X_{a,b}`` with

* row sums ``r_s = P^s_a m^{s,.}_{a,b}`` (given by the partial matrices), and
* column sums ``c_t = P^t_b m^{t,.}_{b,a}`` (by reciprocity).

``X_{a,b}`` is set to the unique table of the log-linear model of
quasi-independence with diagonal effects (supplement, equation C.8),

    x_{st} = alpha_s beta_t            for s != t,
    x_{kk} = alpha_k beta_k psi_k,

with these margins, computed by iterative proportional fitting (IPF) from
``J + diag(psi - 1)``.  ``psi_k > 1`` (``< 1``) makes contacts within stratum
``k`` more (less) likely than under proportionate mixing; ``psi = 1`` gives
proportionate mixing, ``x_{st} = r_s c_t / N``.

The table ``X_{b,a}`` has margins ``(c, r)``, so by uniqueness
``X_{b,a} = X_{a,b}^T`` and IPF is only run for ``a >= b``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Optional, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..predict import assortativity_measures, quasi_independence_tables
from ..predict._assortativity import check_psi
from ._MatrixSampler import _preprocess_population_df, _stratum_label


class FullStratifier:
    r"""
    Fully-stratified contact matrices from partially-stratified ones.

    For every age pair, the table of expected contacts between strata is the
    quasi-independence table with diagonal effects ``psi`` (supplement,
    equation C.8) whose margins are given by the partially-stratified
    matrices and reciprocity (section D.5).  The inputs are checked when the
    object is created; :meth:`fit` does the work.

    Parameters
    ----------
    matrices_partial : dict of str to NDArray
        Partially-stratified contact intensities ``{"<label>->All": (A, A)}``,
        as returned by ``MatrixSampler.generate_partial`` or
        ``MatrixSampler.generate_partial_from_df``.  Entry ``[a, b]`` is the
        mean number of contacts of a respondent in the stratum aged ``a`` with
        people aged ``b``.
    df_pop : pd.DataFrame
        Population sizes, one row per age and stratum, as passed to
        ``MatrixSampler.generate_partial_from_df``.  Every stratum must have a
        positive population at every age.
    psi : dict of str to float or ArrayLike, optional
        Diagonal effects ``psi_k > 0``, one per (composite) stratum.  Either a
        dict keyed by stratum label (e.g. ``"Female_Hispanic"`` with several
        stratification variables) or an array in stratum order (see
        ``labels_``).  If None, the tables are the independence tables
        ``r c^T / N`` (proportionate mixing, ``psi = 1``), computed in closed
        form without IPF.  With two
        strata only the product ``psi_1 psi_2`` (an odds ratio) affects the
        tables.
    strat_var_cols : list of str, optional
        Stratification columns of ``df_pop``.  If None, all columns except
        ``age_col`` and ``pop_col`` are used.
    age_col : str, default "age"
        Age column of ``df_pop``.
    pop_col : str, default "P"
        Population column of ``df_pop``.
    rtol : float, default 1e-6
        Largest allowed relative reciprocity error ``|N_ab - N_ba| / N_ab`` of
        the inputs, where ``N_ab = sum_s P^s_a m^{s,.}_{a,b}``.
    tol : float, optional
        IPF tolerance on the relative row sums (see ``cntmosaic.predict.IPF``).
        Defaults to ``100 * eps`` of float64.
    max_iter : int, default 10_000
        Maximum number of IPF sweeps per age pair.

    Attributes
    ----------
    labels_ : list of str
        Stratum labels in stratum order.
    psi_ : NDArray
        Diagonal effects of shape ``(K,)`` in stratum order.
    matrices_full_ : dict of str to NDArray
        Fully-stratified contact intensities ``{"<s>-><t>": (A, A)}``, with the
        same keys and order as ``MatrixSampler.generate_full``.
    eta_ : NDArray
        Within-stratum proportions ``eta^{k,k}_{a,b} = x^{k,k}_{a,b} / r_k`` of
        shape ``(K, A, A)``: the share of the contacts of stratum ``k`` aged
        ``a`` with people aged ``b`` that are with stratum ``k``.
    q_gupta_ : NDArray
        Gupta's ``Q = (sum_k eta_k - 1) / (K - 1)`` of each table ``X_{a,b}``,
        shape ``(A, A)``.
    q_newman_ : NDArray
        Newman's assortativity coefficient ``(tr X - W) / (N - W)``,
        ``W = sum_k r_k c_k / N``, of each table, shape ``(A, A)``.
    converged_ : NDArray
        Whether IPF converged for each age pair, shape ``(A, A)``.

    Raises
    ------
    ValueError
        If there are fewer than two strata, the matrices do not match the
        strata or ages of ``df_pop``, a population or intensity is not
        positive, ``psi`` is invalid, or the inputs violate reciprocity by more
        than ``rtol``.

    Examples
    --------
    .. code-block:: python

        partial = MatrixSampler(templates).generate_partial_from_df(
            df_pop, strat_var_cols=["ethn"], age_col="AGE", seed=6
        )
        psi = {"Hispanic": 2.0, "NH Black": 2.0, "NH Other": 1.0, "NH White": 1.5}
        fs = FullStratifier(
            partial, df_pop, psi=psi, strat_var_cols=["ethn"], age_col="AGE"
        ).fit()
        fs.matrices_full_["Hispanic->Hispanic"]  # (A, A)
        fs.q_gupta_                              # (A, A)
    """

    def __init__(
        self,
        matrices_partial: Mapping[str, ArrayLike],
        df_pop: pd.DataFrame,
        psi: Optional[Union[Mapping[str, float], ArrayLike]] = None,
        strat_var_cols: Optional[list[str]] = None,
        age_col: str = "age",
        pop_col: str = "P",
        rtol: float = 1e-6,
        tol: Optional[float] = None,
        max_iter: int = 10_000,
    ) -> None:
        _, _, pop, strat_infos = _preprocess_population_df(
            df_pop, strat_var_cols=strat_var_cols, age_col=age_col, pop_col=pop_col
        )
        n_strata, n_ages = pop.shape
        if len(strat_infos) == 0 or n_strata < 2:
            raise ValueError("At least two strata are needed.")
        labels = [str(_stratum_label(s, strat_infos)) for s in range(n_strata)]
        if np.any(~np.isfinite(pop)) or np.any(pop <= 0):
            raise ValueError(
                "Every stratum must have a finite, positive population at every age."
            )

        expected = {f"{label}->All" for label in labels}
        found = set(matrices_partial)
        if found != expected:
            raise ValueError(
                "Keys of the partial matrices do not match the strata of df_pop: "
                f"missing {sorted(expected - found)}, unexpected {sorted(found - expected)}."
            )
        intensity = np.stack(
            [np.asarray(matrices_partial[f"{label}->All"], dtype=float) for label in labels]
        )  # (K, A, A)
        if intensity.shape != (n_strata, n_ages, n_ages):
            raise ValueError(
                f"Partial matrices must have shape {(n_ages, n_ages)}, got "
                f"{intensity.shape[1:]}."
            )
        if np.any(~np.isfinite(intensity)) or np.any(intensity <= 0):
            raise ValueError("Partial matrices must be finite and positive.")

        totals = pop[:, :, None] * intensity  # r[k, a, b] = P^k_a m^{k,.}_{a,b}
        n_ab = totals.sum(0)
        error = np.abs(n_ab - n_ab.T) / n_ab
        if error.max() > rtol:
            raise ValueError(
                "Partial matrices violate reciprocity: the largest relative error "
                f"|N_ab - N_ba| / N_ab is {error.max():.3g} > rtol={rtol}."
            )

        if tol is None:
            tol = 100 * float(np.finfo(np.float64).eps)
        if not (np.isfinite(tol) and tol > 0):
            raise ValueError(f"tol must be positive and finite, got {tol}.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {max_iter}.")

        self.matrices_partial = matrices_partial
        self.df_pop = df_pop
        self.psi = psi
        self.rtol = rtol
        self.tol = float(tol)
        self.max_iter = max_iter
        self._labels = labels
        self._psi = self._check_psi(psi, labels)
        self._pop = pop  # (K, A)
        self._totals = totals  # (K, A, A)

    @staticmethod
    def _check_psi(
        psi: Optional[Union[Mapping[str, float], ArrayLike]], labels: list[str]
    ) -> NDArray:
        """Diagonal effects in stratum order (all ones if not given)."""
        return np.ones(len(labels)) if psi is None else check_psi(psi, labels)

    def fit(self) -> "FullStratifier":
        """
        Construct the fully-stratified matrices and the assortativity measures.

        Returns
        -------
        FullStratifier
            The fitted object.
        """
        n_strata, n_ages = self._pop.shape
        rows_all = self._totals.transpose(1, 2, 0)  # r[a, b, k]
        cols_all = rows_all.transpose(1, 0, 2)  # c[a, b, k] = r[b, a, k]

        lower_a, lower_b = np.tril_indices(n_ages)  # pairs with a >= b
        rows = rows_all[lower_a, lower_b]
        cols = cols_all[lower_a, lower_b]
        # Equal totals up to rtol; make them equal so IPF matches both margins.
        cols = cols * (rows.sum(-1) / cols.sum(-1))[:, None]
        # Without psi, the closed form r c^T / N is used instead of IPF.
        tables, converged = quasi_independence_tables(
            rows, cols, None if self.psi is None else self._psi,
            tol=self.tol, max_iter=self.max_iter,
        )  # (pairs, K, K)

        # X[a, b, s, t]: expected contacts of stratum s aged a with stratum t aged b.
        x = np.empty((n_ages, n_ages, n_strata, n_strata))
        x[lower_a, lower_b] = tables
        x[lower_b, lower_a] = tables.transpose(0, 2, 1)
        diagonal = lower_a == lower_b
        same_age = tables[diagonal]
        x[lower_a[diagonal], lower_b[diagonal]] = (same_age + same_age.transpose(0, 2, 1)) / 2

        done = np.empty((n_ages, n_ages), dtype=bool)
        done[lower_a, lower_b] = converged
        done[lower_b, lower_a] = converged

        intensity = x / self._pop.T[:, None, :, None]  # / P^s_a
        self.labels_ = list(self._labels)
        self.psi_ = self._psi.copy()
        self.matrices_full_ = {
            f"{label_s}->{label_t}": intensity[:, :, s, t]
            for s, label_s in enumerate(self._labels)
            for t, label_t in enumerate(self._labels)
        }

        measures = assortativity_measures(x)
        self.eta_ = measures.eta.transpose(2, 0, 1)
        self.q_gupta_ = measures.q_gupta
        self.q_newman_ = measures.q_newman
        self.converged_ = done

        if not done.all():
            warnings.warn(
                f"IPF did not converge for {int((~done).sum())} of {done.size} age "
                f"pairs within max_iter={self.max_iter} sweeps (tol={self.tol}).",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    def generate_full(self) -> dict[str, NDArray]:
        """
        Fully-stratified contact intensities, in the format of
        ``MatrixSampler.generate_full``.

        Returns
        -------
        dict of str to NDArray
            Copies of ``matrices_full_``: ``{"<s>-><t>": (A, A)}``.
        """
        return {key: m.copy() for key, m in self.matrices_full_.items()}
