"""
Assortativity specified by diagonal effects ``psi`` (supplement, section C.7).

For a ``K x K`` table of contacts between strata with row sums ``r`` and
column sums ``c``, the log-linear model of quasi-independence with diagonal
effects (equation C.8) has cells

    x_{st} = alpha_s beta_t            for s != t,
    x_{kk} = alpha_k beta_k psi_k.

For every ``psi > 0`` there is exactly one such table with the given margins
(Lemma 1), computed by iterative proportional fitting (IPF) from
``J + diag(psi - 1)``, and its diagonal is a feasible fixed diagonal for the
swap-move sampler.  ``psi = 1`` gives proportionate mixing, ``r c^T / N``.

This module provides

* :func:`quasi_independence_tables`: these tables for a batch of margins;
* :func:`assortativity_measures`: the within-stratum proportions and Gupta's
  and Newman's measures of a batch of tables;
* :func:`calibrate_assortativity`: the fixed diagonals for every table that
  :func:`sample_full_counts` samples (its ``diagonal`` argument), used by
  ``Predictor.calibrate``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from tqdm.auto import tqdm

from ._ipf import ipf_factors

try:  # JAX >= 0.7: a config context manager at the top level
    from jax import enable_x64
except ImportError:  # older JAX
    from jax.experimental import enable_x64

_FIT_BATCH = jax.vmap(ipf_factors, in_axes=(0, 0, None, None, None))


def _diagonal_constraints(
    row_sums: NDArray, col_sums: NDArray, delta: NDArray, fixed: NDArray
) -> NDArray:
    """
    Strict feasibility conditions of a fixed diagonal as ``h(delta) < 0``.

    For every fixed stratum ``k`` the table needs ``delta_k < r_k``,
    ``delta_k < c_k`` and ``(r_k - delta_k) + (c_k - delta_k) < N - sum(delta)``
    (Proposition 4 of the supplement).  All three are linear in ``delta``.
    Conditions of free strata are set to ``-inf``.

    Returns
    -------
    NDArray
        Array of shape ``(..., 3, K)``.
    """
    N = row_sums.sum(-1, keepdims=True)
    h = np.stack(
        [
            delta - row_sums,
            delta - col_sums,
            row_sums + col_sums - N - 2 * delta + delta.sum(-1, keepdims=True),
        ],
        axis=-2,
    )
    return np.where(fixed, h, -np.inf)


def _shrink_to_feasible(
    row_sums: NDArray, col_sums: NDArray, delta: NDArray, fixed: NDArray
) -> Tuple[NDArray, NDArray]:
    """
    Move infeasible fixed diagonals towards the independence diagonal.

    The diagonal ``delta0_k = r_k c_k / N`` of the independence table is
    strictly feasible, since every cell of that table is positive.  The
    feasible diagonals form a convex set, so along
    ``delta(s) = delta0 + s (delta - delta0)`` the conditions of
    :func:`_diagonal_constraints` hold for all ``s`` below a bound ``s_max``
    that has a closed form.  Infeasible diagonals are replaced by
    ``delta(0.99 s_max)``, which keeps the starting table strictly inside.

    Parameters
    ----------
    row_sums, col_sums, delta : NDArray
        Margins and diagonal values of shape ``(..., K)``, with ``delta = 0``
        for free strata.
    fixed : NDArray
        Boolean array of shape ``(K,)`` marking the fixed strata.

    Returns
    -------
    Tuple[NDArray, NDArray]
        The adjusted diagonal, and a boolean array of shape ``(...)`` marking
        the tables that were adjusted.
    """
    delta0 = fixed * row_sums * col_sums / row_sums.sum(-1, keepdims=True)
    h0 = _diagonal_constraints(row_sums, col_sums, delta0, fixed)
    h1 = _diagonal_constraints(row_sums, col_sums, delta, fixed)

    violated = h1 >= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        s_bound = np.where(violated, h0 / (h0 - h1), np.inf)
    s_max = s_bound.min(axis=(-2, -1))
    adjusted = s_max <= 1
    s = np.where(adjusted, 0.99 * s_max, 1.0)[..., np.newaxis]
    return delta0 + s * (delta - delta0), adjusted


def check_psi(
    psi: Union[Mapping[str, float], ArrayLike], labels: List[str]
) -> NDArray:
    """
    Diagonal effects ``psi`` as an array in stratum order.

    Parameters
    ----------
    psi : dict of str to float or ArrayLike
        Either ``{label: psi_k}`` with an entry for every stratum, or an array
        of shape ``(K,)`` in the order of ``labels``.
    labels : list of str
        Stratum labels.

    Returns
    -------
    NDArray
        Array of shape ``(K,)``.

    Raises
    ------
    ValueError
        If strata are missing or unknown, the shape is wrong, or an entry is
        not finite and positive.
    """
    if isinstance(psi, Mapping):
        keys = {str(k) for k in psi}
        if keys != set(labels):
            raise ValueError(
                f"psi must have one entry per stratum: missing "
                f"{sorted(set(labels) - keys)}, unexpected {sorted(keys - set(labels))}."
            )
        lookup = {str(k): v for k, v in psi.items()}
        values = np.array([lookup[label] for label in labels], dtype=float)
    else:
        values = np.asarray(psi, dtype=float)
        if values.shape != (len(labels),):
            raise ValueError(f"psi must have shape {(len(labels),)}, got {values.shape}.")
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("psi must be finite and positive.")
    return values


def quasi_independence_tables(
    row_sums: ArrayLike,
    col_sums: ArrayLike,
    psi: Optional[ArrayLike] = None,
    tol: Optional[float] = None,
    max_iter: int = 10_000,
) -> tuple[NDArray, NDArray]:
    """
    Quasi-independence tables with diagonal effects for a batch of margins.

    Returns, for every pair of margins, the unique table of the form (C.8)
    with these margins.  Without ``psi`` this is the independence table
    ``r c^T / N``, computed in closed form; otherwise it is fitted by IPF in
    float64, one vmapped call for the whole batch.  The inputs are not
    checked: margins must be non-negative with equal totals for every table.

    Parameters
    ----------
    row_sums, col_sums : ArrayLike
        Margins of shape ``(..., K)``.
    psi : ArrayLike, optional
        Positive diagonal effects of shape ``(K,)``, common to the batch.
    tol : float, optional
        IPF tolerance on the relative row sums; defaults to ``100 * eps`` of
        float64.
    max_iter : int, default 10_000
        Maximum number of IPF sweeps per table.

    Returns
    -------
    tables : NDArray
        Tables of shape ``(..., K, K)``.
    converged : NDArray
        Boolean array of shape ``(...)``, whether IPF converged.
    """
    r = np.asarray(row_sums, dtype=np.float64)
    c = np.asarray(col_sums, dtype=np.float64)
    batch_shape, K = r.shape[:-1], r.shape[-1]
    if psi is None:
        total = r.sum(-1)[..., None, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            tables = np.where(total > 0, r[..., :, None] * c[..., None, :] / total, 0.0)
        return tables, np.ones(batch_shape, dtype=bool)

    if tol is None:
        tol = 100 * float(np.finfo(np.float64).eps)
    init = np.ones((K, K)) + np.diag(np.asarray(psi, dtype=np.float64) - 1)
    with enable_x64(True):
        alpha, beta, _, converged = _FIT_BATCH(
            jnp.asarray(r.reshape(-1, K)),
            jnp.asarray(c.reshape(-1, K)),
            jnp.asarray(init),
            tol,
            max_iter,
        )
        alpha, beta = np.asarray(alpha), np.asarray(beta)
        converged = np.asarray(converged)
    tables = alpha[:, :, None] * init * beta[:, None, :]
    return tables.reshape(*batch_shape, K, K), converged.reshape(batch_shape)


class AssortativityMeasures(NamedTuple):
    """
    Assortativity of a batch of ``K x K`` tables.

    Attributes
    ----------
    eta : NDArray
        Within-stratum proportions ``eta_k = x_kk / r_k``, shape ``(..., K)``.
    rho : NDArray
        Assortativity relative to proportionate mixing,
        ``rho_k = eta_k N / c_k``, shape ``(..., K)``.
    q_gupta : NDArray
        Gupta's ``Q = (sum_k eta_k - 1) / (K - 1)``, shape ``(...)``.
    q_newman : NDArray
        Newman's coefficient ``(sum_k x_kk - W) / (N - W)`` with
        ``W = sum_k r_k c_k / N``, shape ``(...)``.
    """

    eta: NDArray
    rho: NDArray
    q_gupta: NDArray
    q_newman: NDArray


def _measures(diagonal: NDArray, rows: NDArray, cols: NDArray) -> AssortativityMeasures:
    """Measures from the diagonal and margins, each of shape ``(..., K)``.

    Strata with a zero row (column) sum give ``NaN`` for ``eta`` (``rho``).
    """
    K = diagonal.shape[-1]
    total = rows.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = np.where(rows > 0, diagonal / rows, np.nan)
        rho = np.where(cols > 0, eta * total[..., None] / cols, np.nan)
        expected = (rows * cols).sum(-1) / total
        q_newman = (diagonal.sum(-1) - expected) / (total - expected)
    q_gupta = (eta.sum(-1) - 1) / (K - 1)
    return AssortativityMeasures(eta, rho, q_gupta, q_newman)


def assortativity_measures(tables: ArrayLike) -> AssortativityMeasures:
    """
    Within-stratum proportions and Gupta's and Newman's measures of tables.

    Parameters
    ----------
    tables : ArrayLike
        Tables of shape ``(..., K, K)``, rows indexed by the stratum of the
        respondent and columns by the stratum of the contact.

    Returns
    -------
    AssortativityMeasures
        ``eta``, ``rho`` of shape ``(..., K)`` and ``q_gupta``, ``q_newman`` of
        shape ``(...)``.
    """
    x = np.asarray(tables, dtype=float)
    return _measures(np.diagonal(x, axis1=-2, axis2=-1), x.sum(-1), x.sum(-2))


@dataclass
class Calibration:
    """
    Result of :func:`calibrate_assortativity`.

    Attributes
    ----------
    strata : list of str
        Stratum labels.
    psi : NDArray
        Diagonal effects of shape ``(K,)``, or None for proportionate mixing.
    per_draw : bool
        Whether a table was fitted for every posterior draw.
    eta : NDArray
        Within-stratum proportions ``eta^{kk}_{ab}`` of the fitted tables:
        shape ``(S, K, A, A)`` per draw, ``(K, A, A)`` when compressed (where
        the fixed diagonal of a draw is ``eta`` times its margins, unless it
        had to be adjusted).
    diagonal : NDArray
        Fixed within-stratum counts ``X^{kk}_ab`` of every sampled table,
        shape ``(S, K, A, A)``, after any adjustment; mirrored for ``a < b``.
    q_gupta, q_newman : NDArray
        Measures of each table actually sampled, shape ``(S, A, A)``.
    overall : AssortativityMeasures
        Measures of the table summed over all age pairs, per draw: ``eta`` and
        ``rho`` of shape ``(S, K)``, the Qs of shape ``(S,)``.
    n_tables : int
        Number of tables per call of the sampler (draws x age pairs a >= b).
    n_adjusted : int
        Compressed mode: number of tables whose diagonal had to be moved to be
        feasible.  Zero per draw.
    max_eta_change : float
        Compressed mode: largest change of a fraction from that adjustment.
    n_not_converged : int
        Number of tables for which IPF did not converge.
    counts : dict of str to NDArray or None
        With two strata, the calibrated tables themselves
        ``{"k->l": (S, A, A)}``: a fixed diagonal determines a ``2 x 2`` table.
    """

    strata: List[str]
    psi: Optional[NDArray]
    per_draw: bool
    eta: NDArray
    diagonal: NDArray
    q_gupta: NDArray
    q_newman: NDArray
    overall: AssortativityMeasures
    n_tables: int
    n_adjusted: int = 0
    max_eta_change: float = 0.0
    n_not_converged: int = 0
    counts: Optional[Dict[str, NDArray]] = None


def calibrate_assortativity(
    z_marg: Dict[str, NDArray],
    psi: Optional[ArrayLike] = None,
    per_draw: bool = True,
    chunk_size: Optional[int] = 500,
    progress: bool = True,
) -> Calibration:
    """
    Fixed diagonals implied by diagonal effects ``psi`` for every sampled table.

    The tables are those of :func:`sample_full_counts`: for every posterior
    draw, the age pairs ``a > b`` with row sums ``z^k_ab`` and column sums
    ``z^l_ba`` (totals reconciled in the same way), and the symmetric tables
    of the pairs ``a = b``.  For each, the quasi-independence table with
    diagonal effects ``psi`` gives the within-stratum proportions
    ``eta^{kk}_ab = x_kk / z^k_ab``.  Proportions for ``a < b`` follow by
    reciprocity and are filled in for reference.

    With ``per_draw=True`` a table is fitted for every draw.  With
    ``per_draw=False`` one table is fitted per age pair, on the posterior mean
    of the margins, and its proportions are used for every draw; for draws
    where ``eta z^k_ab`` is not a feasible diagonal, the diagonal is moved
    towards that of the independence table until it is feasible.  With
    two strata the tables are always fitted per draw.

    Parameters
    ----------
    z_marg : Dict[str, NDArray]
        Partially stratified counts ``{label: (S, A, A)}`` (output of
        :func:`z_marginals`).
    psi : ArrayLike, optional
        Diagonal effects of shape ``(K,)`` in the order of ``z_marg``.  None
        gives proportionate mixing (``psi = 1``) in closed form.
    per_draw : bool, default True
        Fit a table for every posterior draw.
    chunk_size : int or None, default 500
        Number of draws fitted per IPF call when ``per_draw=True``; None fits
        all draws at once.
    progress : bool, default True
        Show a progress bar over the chunks.

    Returns
    -------
    Calibration
        Proportions, measures and diagnostics.
    """
    from ._predict import _reconcile_totals

    strata = list(z_marg)
    Z = np.stack([np.asarray(z_marg[k], dtype=float) for k in strata], axis=1)
    S, K, A, _ = Z.shape
    if K < 2:
        raise ValueError("At least two strata are needed.")
    psi_arr = None if psi is None else np.asarray(psi, dtype=float)
    per_draw = per_draw or K == 2
    a, b = np.tril_indices(A, k=-1)
    same = np.arange(A)

    def margins(z):
        """Margins of the tables, as in sample_full_counts."""
        rows, cols, _ = _reconcile_totals(
            np.moveaxis(z[:, :, a, b], 1, -1), np.moveaxis(z[:, :, b, a], 1, -1)
        )
        return rows, cols, np.moveaxis(z[:, :, same, same], 1, -1)

    rows, cols, m_same = margins(Z)  # (S, P, K), (S, P, K), (S, A, K)
    n_not_converged = 0
    tables_off = tables_same = None

    if per_draw:
        step = S if chunk_size is None else chunk_size
        diag_off = np.empty_like(rows)
        diag_same = np.empty_like(m_same)
        if K == 2:
            tables_off = np.empty(rows.shape + (K,))
            tables_same = np.empty(m_same.shape + (K,))
        for start in tqdm(
            range(0, S, step), desc="Calibrating", disable=not progress, leave=False
        ):
            chunk = slice(start, start + step)
            t_off, ok_off = quasi_independence_tables(rows[chunk], cols[chunk], psi_arr)
            t_same, ok_same = quasi_independence_tables(
                m_same[chunk], m_same[chunk], psi_arr
            )
            t_same = (t_same + t_same.swapaxes(-1, -2)) / 2
            n_not_converged += int((~ok_off).sum() + (~ok_same).sum())
            diag_off[chunk] = np.diagonal(t_off, axis1=-2, axis2=-1)
            diag_same[chunk] = np.diagonal(t_same, axis1=-2, axis2=-1)
            if K == 2:
                tables_off[chunk], tables_same[chunk] = t_off, t_same
        n_adjusted, max_change = 0, 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            eta_off = np.where(rows > 0, diag_off / rows, 0.0)
            eta_back = np.where(cols > 0, diag_off / cols, 0.0)
            eta_same = np.where(m_same > 0, diag_same / m_same, 0.0)
        eta = np.zeros((S, K, A, A))
        eta[..., a, b] = np.moveaxis(eta_off, -1, 1)
        eta[..., b, a] = np.moveaxis(eta_back, -1, 1)
        eta[..., same, same] = np.moveaxis(eta_same, -1, 1)
    else:
        # One table per age pair, on the posterior mean of the margins.
        rows_c, cols_c, same_c = margins(Z.mean(0, keepdims=True))
        t_off, ok_off = quasi_independence_tables(rows_c[0], cols_c[0], psi_arr)
        t_same, ok_same = quasi_independence_tables(same_c[0], same_c[0], psi_arr)
        n_not_converged = int((~ok_off).sum() + (~ok_same).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            eta_off = np.where(rows_c[0] > 0, np.diagonal(t_off, 0, -2, -1) / rows_c[0], 0.0)
            eta_back = np.where(cols_c[0] > 0, np.diagonal(t_off, 0, -2, -1) / cols_c[0], 0.0)
            eta_same = np.where(same_c[0] > 0, np.diagonal(t_same, 0, -2, -1) / same_c[0], 0.0)
        eta = np.zeros((K, A, A))
        eta[:, a, b] = eta_off.T
        eta[:, b, a] = eta_back.T
        eta[:, same, same] = eta_same.T
        # The diagonal each draw is sampled with, after any adjustment.
        fixed = np.ones(K, dtype=bool)
        diag_off, adj_off = _shrink_to_feasible(rows, cols, eta_off * rows, fixed)
        diag_same, adj_same = _shrink_to_feasible(m_same, m_same, eta_same * m_same, fixed)
        n_adjusted = int(adj_off.sum() + adj_same.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            change_off = np.abs(eta_off - np.where(rows > 0, diag_off / rows, 0.0))
            change_same = np.abs(eta_same - np.where(m_same > 0, diag_same / m_same, 0.0))
        max_change = float(max(change_off.max(initial=0.0), change_same.max(initial=0.0)))

    # Measures of each sampled table: (a, b) and its transpose (b, a)
    forward = _measures(diag_off, rows, cols)
    backward = _measures(diag_off, cols, rows)
    on_same = _measures(diag_same, m_same, m_same)
    q_gupta = np.empty((S, A, A))
    q_newman = np.empty((S, A, A))
    for q, name in ((q_gupta, "q_gupta"), (q_newman, "q_newman")):
        q[:, a, b] = getattr(forward, name)
        q[:, b, a] = getattr(backward, name)
        q[:, same, same] = getattr(on_same, name)

    # Table summed over all age pairs (both directions): symmetric, R = C.
    diag_total = 2 * diag_off.sum(1) + diag_same.sum(1)
    margin_total = rows.sum(1) + cols.sum(1) + m_same.sum(1)
    overall = _measures(diag_total, margin_total, margin_total)

    # Fixed diagonal of every table, mirrored for a < b by reciprocity
    diagonal = np.zeros((S, K, A, A))
    diagonal[..., a, b] = np.moveaxis(diag_off, -1, 1)
    diagonal[..., b, a] = np.moveaxis(diag_off, -1, 1)
    diagonal[..., same, same] = np.moveaxis(diag_same, -1, 1)

    counts = None
    if K == 2:
        X = np.zeros((S, K, K, A, A))
        X[..., a, b] = np.moveaxis(tables_off, 1, -1)
        X[..., b, a] = np.moveaxis(tables_off, 1, -1).swapaxes(1, 2)
        X[..., same, same] = np.moveaxis(tables_same, 1, -1)
        counts = {
            f"{k}->{l}": X[:, i, j] for i, k in enumerate(strata) for j, l in enumerate(strata)
        }

    return Calibration(
        strata=strata,
        psi=psi_arr,
        per_draw=per_draw,
        eta=eta,
        diagonal=diagonal,
        q_gupta=q_gupta,
        q_newman=q_newman,
        overall=overall,
        n_tables=S * (len(a) + A),
        n_adjusted=n_adjusted,
        max_eta_change=max_change,
        n_not_converged=n_not_converged,
        counts=counts,
    )
