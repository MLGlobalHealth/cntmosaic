"""
Iterative proportional fitting (IPF).

Given positive row sums ``r``, positive column sums ``c`` with the same total
and a positive starting table ``X0``, IPF finds the unique table of the form

    X = diag(alpha) X0 diag(beta),    alpha, beta > 0,

with row sums ``r`` and column sums ``c`` (Sinkhorn, 1967).  It alternately
rescales the rows to match ``r`` and the columns to match ``c``.  Only
``alpha`` and ``beta`` are updated; ``X0`` is never copied.

In section C.7 of the g-mix supplement, starting from ``X0 = J + diag(psi - 1)``
gives the log-linear model of quasi-independence with diagonal effects (C.8).

Two layers are provided:

* :func:`ipf_factors` is a pure, jitted function with no input checks.  It can
  be used inside ``jax.jit`` and ``jax.vmap``, e.g. over age pairs and
  posterior draws, with a shared starting table
  (``in_axes=(0, 0, None, None, None)``).
* :class:`IPF` checks its inputs, calls :func:`ipf_factors` and stores the
  fitted table in scikit-learn style.

References
----------
Deming, W. E. and Stephan, F. F. (1940). On a least squares adjustment of a
sampled frequency table when the expected marginal totals are known. The
Annals of Mathematical Statistics 11, 427-444.

Fienberg, S. E. (1970). An iterative procedure for estimation in contingency
tables. The Annals of Mathematical Statistics 41, 907-917.

Sinkhorn, R. (1967). Diagonal equivalence to matrices with prescribed row and
column sums. The American Mathematical Monthly 74, 402-405.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ._polytope_sampler import check_margins


class IPFFactors(NamedTuple):
    """
    Output of :func:`ipf_factors`.

    Attributes
    ----------
    row_factors : Array
        Row scaling factors ``alpha`` of shape ``(R,)``.
    col_factors : Array
        Column scaling factors ``beta`` of shape ``(C,)``.
    n_iter : Array
        Number of sweeps (a row step followed by a column step) used.
    converged : Array
        Whether every row sum is within ``tol`` of its target, relative to it.
    """

    row_factors: Array
    col_factors: Array
    n_iter: Array
    converged: Array


@jax.jit
def ipf_factors(
    row_sums: Array,
    col_sums: Array,
    init: Array,
    tol: ArrayLike,
    max_iter: ArrayLike,
) -> IPFFactors:
    """
    Scaling factors of the IPF table, as a pure function.

    The fitted table is ``row_factors[:, None] * init * col_factors[None, :]``.
    Only the factors are returned, so that batches over many margins (e.g.
    age pairs and posterior draws) need not store every table.

    The inputs are not checked; use :class:`IPF` for checked, eager use.
    ``tol`` and ``max_iter`` are traced, so changing them does not recompile.
    Under ``jax.vmap`` the loop runs until every element of the batch has
    stopped, and elements that have stopped are left unchanged, so
    ``n_iter`` and ``converged`` are per element.

    Each margin is divided by its own total before fitting, and the row
    factors are multiplied by the row total afterwards.  The result does not
    depend on the scale of the margins, and float32 does not overflow or
    underflow when the margins are large counts.  If the two totals differ
    slightly, the row sums are matched and the column sums are matched up to
    the factor ``sum(r) / sum(c)``.

    Parameters
    ----------
    row_sums : Array
        Non-negative row sums ``r`` of shape ``(R,)``.  Rows (and columns)
        with a zero sum stay at zero and are left out of the stopping rule.
    col_sums : Array
        Non-negative column sums ``c`` of shape ``(C,)``, with the same total.
    init : Array
        Positive starting table of shape ``(R, C)``.
    tol : ArrayLike
        Stop once ``max_i |rowsum_i / r_i - 1| <= tol``.  After each sweep the
        column sums are exact, so only the row sums are checked.
    max_iter : ArrayLike
        Maximum number of sweeps.

    Returns
    -------
    IPFFactors
        Row and column factors, number of sweeps and convergence flag.
    """
    row_total = row_sums.sum()
    r = row_sums / row_total
    c = col_sums / col_sums.sum()
    dtype = jnp.result_type(r, c, init)

    def row_error(alpha, beta):
        # Rows with a zero target stay at zero and are not checked.
        positive = r > 0
        ratio = alpha * (init @ beta) / jnp.where(positive, r, 1.0)
        return jnp.where(positive, jnp.abs(ratio - 1), 0.0).max()

    def sweep(state):
        alpha, beta, n_iter = state
        alpha = r / (init @ beta)
        beta = c / (init.T @ alpha)
        return alpha, beta, n_iter + 1

    def keep_going(state):
        alpha, beta, n_iter = state
        return (row_error(alpha, beta) > tol) & (n_iter < max_iter)

    start = (
        jnp.ones(r.shape, dtype=dtype),
        jnp.ones(c.shape, dtype=dtype),
        jnp.zeros((), dtype=jnp.int32),
    )
    alpha, beta, n_iter = jax.lax.while_loop(keep_going, sweep, start)
    converged = row_error(alpha, beta) <= tol
    return IPFFactors(alpha * row_total, beta, n_iter, converged)


class IPF:
    """
    Iterative proportional fitting of a positive table to given margins.

    Finds the unique table ``X = diag(alpha) init diag(beta)`` with row sums
    ``row_sums`` and column sums ``col_sums``.  The inputs are checked when
    the object is created; :meth:`fit` runs :func:`ipf_factors`.

    Parameters
    ----------
    row_sums : ArrayLike
        Row sums ``r`` of shape ``(R,)``.  All entries must be positive.
    col_sums : ArrayLike
        Column sums ``c`` of shape ``(C,)``.  All entries must be positive and
        their total must equal that of ``row_sums`` (relative tolerance 1e-6).
    init : ArrayLike, optional
        Starting table of shape ``(R, C)`` with positive entries.  Defaults to
        a table of ones, for which the result is the independence table
        ``r c^T / N``.
    tol : float, optional
        Stop once every row sum is within ``tol`` of its target, relative to
        it.  Defaults to ``100 * eps`` of the floating point type.
    max_iter : int, optional
        Maximum number of sweeps.  A warning is issued if IPF has not
        converged after this many sweeps.

    Attributes
    ----------
    result_ : Array
        Fitted table of shape ``(R, C)``.
    row_factors_ : Array
        Row scaling factors ``alpha`` of shape ``(R,)``.
    col_factors_ : Array
        Column scaling factors ``beta`` of shape ``(C,)``.
    n_iter_ : int
        Number of sweeps used.
    converged_ : bool
        Whether the row sums reached ``tol``.

    Raises
    ------
    ValueError
        If the margins are not one-dimensional, finite and positive, if their
        totals differ, if ``init`` has the wrong shape or an entry that is
        not finite and positive, or if ``tol`` or ``max_iter`` is invalid.

    Examples
    --------
    Quasi-independence with diagonal effects (supplement, equation C.8):

    >>> import jax.numpy as jnp
    >>> r = jnp.array([0.2, 0.3, 0.5])
    >>> c = jnp.array([0.4, 0.4, 0.2])
    >>> psi = jnp.array([2.0, 1.0, 0.5])
    >>> init = jnp.ones((3, 3)) + jnp.diag(psi - 1)
    >>> x = IPF(r, c, init).fit().result_
    """

    def __init__(
        self,
        row_sums: ArrayLike,
        col_sums: ArrayLike,
        init: Optional[ArrayLike] = None,
        tol: Optional[float] = None,
        max_iter: int = 10_000,
    ) -> None:
        r, c = check_margins(row_sums, col_sums)
        if r.ndim != 1 or c.ndim != 1:
            raise ValueError(
                f"Row and column sums must be one-dimensional, got shapes "
                f"{r.shape} and {c.shape}."
            )
        for name, m in (("Row", r), ("Column", c)):
            if m.size == 0:
                raise ValueError(f"{name} sums must not be empty.")
            if jnp.any(m <= 0):
                raise ValueError(f"{name} sums must be positive.")

        shape = (r.shape[0], c.shape[0])
        if init is None:
            x0 = jnp.ones(shape, dtype=r.dtype)
        else:
            x0 = jnp.asarray(init, dtype=r.dtype)
            if x0.shape != shape:
                raise ValueError(
                    f"Initial table must have shape {shape}, got {x0.shape}."
                )
            if not jnp.all(jnp.isfinite(x0)):
                raise ValueError("Initial table must be finite.")
            if jnp.any(x0 <= 0):
                raise ValueError("Initial table must be positive.")

        if tol is None:
            tol = 100 * float(jnp.finfo(r.dtype).eps)
        if isinstance(tol, bool) or not (tol > 0 and jnp.isfinite(tol)):
            raise ValueError(f"tol must be positive and finite, got {tol}.")
        if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {max_iter}.")

        self.row_sums = r
        self.col_sums = c
        self.init = x0
        self.tol = float(tol)
        self.max_iter = max_iter

    def fit(self) -> "IPF":
        """
        Run IPF and store the fitted table.

        Returns
        -------
        IPF
            The fitted object.
        """
        alpha, beta, n_iter, converged = ipf_factors(
            self.row_sums, self.col_sums, self.init, self.tol, self.max_iter
        )
        self.row_factors_ = alpha
        self.col_factors_ = beta
        self.result_ = alpha[:, None] * self.init * beta[None, :]
        self.n_iter_ = int(n_iter)
        self.converged_ = bool(converged)
        if not self.converged_:
            warnings.warn(
                f"IPF did not converge within max_iter={self.max_iter} sweeps "
                f"(tol={self.tol}).",
                RuntimeWarning,
                stacklevel=2,
            )
        return self
