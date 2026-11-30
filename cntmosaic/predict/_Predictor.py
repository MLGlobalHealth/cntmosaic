from __future__ import annotations

import warnings

from collections.abc import Mapping
from typing import Any, Dict, List, Literal, Optional, Union

import jax
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ..analysis import ModelSummariser
from ..dataloader import ContactSurveyLoader
from ._assortativity import Calibration, calibrate_assortativity, check_psi
from ._predict import (
    _compute_P_sa,
    counts_to_intensities,
    sample_full_counts,
    spectral_radius as _spectral_radius_fn,
    z_marginals,
)


class Predictor:
    """
    Posterior-predictive engine for fully stratified contact intensity matrices.

    Wraps a fitted ``ModelSummariser`` and its associated ``ContactSurveyLoader``
    to predict fully stratified contact intensity matrices from a partially
    stratified model.  The partially stratified contact counts (z-marginals)
    are computed lazily on first use and cached so repeated calls do not
    recompute them.

    Only genmix models with PARTIAL stratification are supported (i.e. models
    whose ``model_type == "genmix"`` and whose dataloader carries ``strat_data``).

    Parameters
    ----------
    summariser : ModelSummariser
        A fitted partially-stratified model summariser.
    dataloader : ContactSurveyLoader
        The dataloader used to prepare the model data.  Must have
        ``strat_data`` attached.

    Raises
    ------
    TypeError
        If *summariser* is not a ``ModelSummariser`` instance.
    ValueError
        If *summariser* is an agemix model (unsupported).
        If *dataloader* has no ``strat_data``.

    Examples
    --------
    >>> predictor = Predictor(summariser, dataloader)
    >>> predictor.calibrate({"Male": 2.0, "Female": 1.5})  # optional
    >>> predictor.info()
    >>> cint_dict = predictor.predict_full_matrices(jax.random.key(0))
    >>> cint_dict["Male->Female"].shape   # (S, A, A)
    >>> rho = predictor.spectral_radius(jax.random.key(1))
    """

    def __init__(
        self,
        summariser: ModelSummariser,
        dataloader: ContactSurveyLoader,
    ) -> None:
        if not isinstance(summariser, ModelSummariser):
            raise TypeError(
                f"summariser must be a ModelSummariser instance, "
                f"got {type(summariser).__name__}"
            )
        if summariser.model_type != "genmix":
            raise ValueError(
                "Predictor only supports genmix (partially-stratified) models. "
                f"Got model_type={summariser.model_type!r}."
            )
        if dataloader.strat_data is None:
            raise ValueError(
                "dataloader must have strat_data attached. "
                "The predict pipeline requires stratification proportions."
            )

        self.summariser = summariser
        self.dataloader = dataloader

        self._z_marg: Optional[Dict[str, NDArray]] = None
        self._calibration: Optional[Calibration] = None

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _ensure_z_marginals(self) -> None:
        if self._z_marg is None:
            self._z_marg = z_marginals(self.summariser, self.dataloader)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def strata(self) -> List[str]:
        """Source stratum labels inferred from the fitted model."""
        self._ensure_z_marginals()
        return list(self._z_marg.keys())

    def _calibrated(self, name: str) -> Calibration:
        if self._calibration is None:
            raise AttributeError(f"{name} is only set by calibrate().")
        return self._calibration

    @property
    def psi_(self) -> NDArray:
        """Diagonal effects ``psi`` of shape ``(K,)`` set by :meth:`calibrate`."""
        return self._calibrated("psi_").psi

    @property
    def per_draw_(self) -> bool:
        """Whether :meth:`calibrate` fitted a table for every posterior draw."""
        return self._calibrated("per_draw_").per_draw

    @property
    def eta_(self) -> NDArray:
        """Within-stratum proportions ``eta^{kk}_ab`` of the fitted tables.

        Shape ``(S, K, A, A)`` per draw, ``(K, A, A)`` when compressed,
        indexed ``[..., k, a, b]`` by stratum, respondent age and contact age.
        """
        return self._calibrated("eta_").eta

    @property
    def diagonal_(self) -> NDArray:
        """Fixed within-stratum counts ``X^{kk}_ab`` of every sampled table.

        Shape ``(S, K, A, A)``, after any adjustment in compressed mode.
        """
        return self._calibrated("diagonal_").diagonal

    @property
    def q_gupta_(self) -> NDArray:
        """Gupta's Q of every sampled table, shape ``(S, A, A)``."""
        return self._calibrated("q_gupta_").q_gupta

    @property
    def q_newman_(self) -> NDArray:
        """Newman's assortativity coefficient of every sampled table, ``(S, A, A)``."""
        return self._calibrated("q_newman_").q_newman

    @property
    def n_adjusted_(self) -> int:
        """Compressed mode: number of tables whose diagonal had to be moved."""
        return self._calibrated("n_adjusted_").n_adjusted

    # ------------------------------------------------------------------
    # Calibration of the assortativity
    # ------------------------------------------------------------------

    def calibrate(
        self,
        psi: Union[Mapping[str, float], ArrayLike],
        per_draw: bool = True,
        chunk_size: Optional[int] = 500,
        progress: bool = True,
    ) -> "Predictor":
        """
        Fix the within-stratum contacts of the predicted tables through ``psi``.

        For every table that :meth:`predict_full_matrices` samples (posterior
        draw and age pair), the quasi-independence table with diagonal effects
        ``psi`` and the table's margins is computed by iterative proportional
        fitting (supplement, section C.7).  Its diagonal is always a feasible
        fixed diagonal, and :meth:`predict_full_matrices` then samples
        uniformly from the tables with that diagonal.  ``psi_k > 1``
        (``< 1``) makes contacts within stratum ``k`` more (less) likely than
        under proportionate mixing; ``psi = 1`` gives the diagonal of
        proportionate mixing.

        Calling ``calibrate`` again replaces the calibration;
        :meth:`reset_calibration` removes it.

        Parameters
        ----------
        psi : dict of str to float or ArrayLike
            Positive diagonal effects, either ``{label: psi_k}`` for every
            stratum or an array in the order of :attr:`strata`.
        per_draw : bool, default True
            If True, fit a table for every posterior draw and age pair, so
            every diagonal is feasible.  If False (compressed), fit one table
            per age pair on the posterior mean of the margins and use its
            within-stratum proportions for every draw; diagonals that are
            infeasible for a draw are moved towards proportionate mixing, with
            a warning.  With two strata the tables are always
            fitted per draw: only ``psi_1 psi_2`` matters, and the fitted
            table is the prediction itself.
        chunk_size : int or None, default 500
            Number of posterior draws fitted at once when ``per_draw=True``.
        progress : bool, default True
            Show a progress bar.

        Returns
        -------
        Predictor
            ``self``.

        Raises
        ------
        ValueError
            If ``psi`` does not have a finite, positive entry for every stratum.
        """
        self._ensure_z_marginals()
        values = check_psi(psi, self.strata)
        self._calibration = calibrate_assortativity(
            self._z_marg, values, per_draw=per_draw, chunk_size=chunk_size,
            progress=progress,
        )
        if self._calibration.n_adjusted:
            cal = self._calibration
            warnings.warn(
                f"The within-stratum proportions of the mean margins give an "
                f"infeasible diagonal for {cal.n_adjusted} of {cal.n_tables} tables; "
                "their diagonal was moved towards that of proportionate mixing until "
                f"feasible (largest change of a proportion: {cal.max_eta_change:.3f}). "
                "Use per_draw=True to fit every table.",
                stacklevel=2,
            )
        if self._calibration.n_not_converged:
            warnings.warn(
                f"IPF did not converge for {self._calibration.n_not_converged} of "
                f"{self._calibration.n_tables} tables.",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    def reset_calibration(self) -> None:
        """Remove the calibration; tables are then sampled without a fixed diagonal."""
        self._calibration = None

    def info(self, verbose: bool = True) -> pd.DataFrame:
        """
        Summarise the assortativity implied by the calibration.

        Reports, over posterior draws (mean and 95% interval), measures of the
        table of contacts summed over all age pairs: Gupta's Q, Newman's
        assortativity coefficient, and per stratum the share of contacts
        within the stratum (``eta``) and that share relative to proportionate
        mixing (``rho``).  These depend only on the fixed diagonal and the
        margins, so they hold for every table that is sampled.

        Before :meth:`calibrate`, the measures of proportionate mixing
        (``psi = 1``) are reported for reference.  Note that uncalibrated
        sampling is uniform over all tables with the given margins, not
        proportionate mixing.  Also note that with ``psi = 1`` every table has
        ``Q = 0``, but the table summed over age pairs generally does not:
        a sum of independence tables is not itself an independence table.
        Per-table values are in :attr:`q_gupta_` and :attr:`q_newman_`.

        Parameters
        ----------
        verbose : bool, default True
            Print the summary.

        Returns
        -------
        pd.DataFrame
            One row per measure, with columns ``mean``, ``lower`` (2.5%) and
            ``upper`` (97.5%).
        """
        self._ensure_z_marginals()
        cal = self._calibration
        if cal is None:
            cal = calibrate_assortativity(self._z_marg, None, progress=False)
        o = cal.overall
        values = {"Gupta's Q": o.q_gupta, "Newman's Q": o.q_newman}
        for i, k in enumerate(cal.strata):
            values[f"eta[{k}]"] = o.eta[:, i]
        for i, k in enumerate(cal.strata):
            values[f"rho[{k}]"] = o.rho[:, i]
        table = pd.DataFrame(
            {
                name: {
                    "mean": np.nanmean(v),
                    "lower": np.nanquantile(v, 0.025),
                    "upper": np.nanquantile(v, 0.975),
                }
                for name, v in values.items()
            }
        ).T

        if verbose:
            if self._calibration is None:
                header = [
                    "Not calibrated: tables are sampled uniformly, without a fixed "
                    "diagonal.",
                    "Reference values for proportionate mixing (psi = 1):",
                ]
            else:
                psi_text = ", ".join(f"{k}: {v:g}" for k, v in zip(cal.strata, cal.psi))
                mode = "per draw" if cal.per_draw else "compressed (posterior mean margins)"
                header = [f"psi = {{{psi_text}}}", f"Calibration: {mode}"]
                if not cal.per_draw:
                    header.append(
                        f"Adjusted diagonals: {cal.n_adjusted} of {cal.n_tables} tables "
                        f"({100 * cal.n_adjusted / cal.n_tables:.2f}%), largest change "
                        f"of eta: {cal.max_eta_change:.3f}"
                    )
            header.append(
                "Contacts summed over all age pairs; mean and 95% interval over "
                "posterior draws:"
            )
            print("\n".join(header))
            print(table.to_string(float_format=lambda x: f"{x:.3f}"))
        return table

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def predict_full_matrices(
        self,
        key: jax.Array,
        num_warmup: Optional[int] = None,
        sampler: Literal["swap", "hit_and_run"] = "swap",
        chunk_size: Optional[int] = None,
        progress: bool = True,
    ) -> Dict[str, NDArray]:
        """
        Sample fully stratified contact intensity matrices.

        For every posterior draw and pair of age groups ``(a, b)``, the
        ``K x K`` table of fully stratified contact counts is known only
        through its row sums ``z^k_ab`` and, by reciprocity, its column sums
        ``z^l_ba``.  Each table is drawn uniformly from all non-negative
        tables with these margins, with swap moves by default (see
        :func:`sample_full_counts`), and the counts are divided by the
        stratified population sizes to give contact intensities.

        After :meth:`calibrate`, the diagonal of every table (the contacts
        within each stratum) is fixed at the calibrated values and the other
        cells are sampled uniformly.  With two strata a fixed diagonal
        determines the table, so the calibrated tables are returned directly.

        Parameters
        ----------
        key : jax.Array
            JAX PRNG key.
        num_warmup : int or None, optional
            Burn-in per table: sweeps of ``K * K`` moves for swap moves, steps
            for hit-and-run.  If ``None`` (default), 10 sweeps or 1600 steps.
            With two strata (``K = 2``) the tables are drawn exactly, and the
            burn-in is irrelevant.
        sampler : {"swap", "hit_and_run"}, optional
            Sampler for the tables (default ``"swap"``).
        chunk_size : int or None, optional
            Number of posterior draws sampled at once (see
            :func:`sample_full_counts`).  ``None`` (default) samples all draws
            at once.
        progress : bool, optional
            Show a progress bar over the chunks (default ``True``).

        Returns
        -------
        Dict[str, NDArray]
            Dictionary mapping ``"source->target"`` stratum pairs to predicted
            fully stratified contact intensity matrices of shape ``(S, A, A)``,
            where S is the number of posterior samples and A is the number of
            age groups.
        """
        self._ensure_z_marginals()
        cal = self._calibration
        if cal is not None and cal.counts is not None:
            counts = {k: v.copy() for k, v in cal.counts.items()}
        else:
            diagonal = None
            if cal is not None:
                diagonal = {k: cal.diagonal[:, i] for i, k in enumerate(cal.strata)}
            counts = sample_full_counts(
                self._z_marg,
                key,
                num_warmup=num_warmup,
                sampler=sampler,
                chunk_size=chunk_size,
                progress=progress,
                diagonal=diagonal,
            )
        return counts_to_intensities(counts, _compute_P_sa(self.dataloader))

    def spectral_radius(
        self,
        key: jax.Array,
        method: str = "generalised",
        num_warmup: Optional[int] = None,
        sampler: Literal["swap", "hit_and_run"] = "swap",
        chunk_size: Optional[int] = None,
        progress: bool = True,
    ) -> Union[float, NDArray]:
        """
        Compute the spectral radius of the predicted fully stratified matrices.

        Calls :meth:`predict_full_matrices` internally (using the calibration,
        if any), then passes the result to the :func:`spectral_radius` free
        function.

        Parameters
        ----------
        key : jax.Array
            JAX PRNG key passed to :meth:`predict_full_matrices`.
        method : {"generalised", "age"}, optional
            Spectral radius method (default ``"generalised"``).
        num_warmup : int or None, optional
            Burn-in per table, passed to :meth:`predict_full_matrices`.
        sampler : {"swap", "hit_and_run"}, optional
            Sampler passed to :meth:`predict_full_matrices` (default
            ``"swap"``).
        chunk_size : int or None, optional
            Passed to :meth:`predict_full_matrices`.
        progress : bool, optional
            Passed to :meth:`predict_full_matrices`.

        Returns
        -------
        float or NDArray
            Scalar for point-estimate matrices; array of shape ``(S,)`` for
            posterior sample matrices.
        """
        matrices = self.predict_full_matrices(
            key, num_warmup=num_warmup, sampler=sampler, chunk_size=chunk_size,
            progress=progress,
        )
        return _spectral_radius_fn(matrices, self.dataloader, method=method)

    def clear_cache(self) -> None:
        """Clear the cached z-marginals and the calibration, which depends on them.

        Forces recomputation on the next call to :meth:`predict_full_matrices`
        or :meth:`spectral_radius`.
        """
        self._z_marg = None
        self._calibration = None

    def get_cache_info(self) -> Dict[str, Any]:
        """Return information about the lazy-loaded cache.

        Returns
        -------
        dict
            ``z_marginals_loaded`` — whether z-marginals have been computed.
            ``strata``             — stratum labels, or ``"not loaded"``.
            ``model_type``         — ``"genmix"``.
        """
        loaded = self._z_marg is not None
        return {
            "z_marginals_loaded": loaded,
            "strata": self.strata if loaded else "not loaded",
            "model_type": self.summariser.model_type,
            "calibrated": self._calibration is not None,
        }

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        loaded = self._z_marg is not None
        strata_repr = str(self.strata) if loaded else "not loaded"
        return (
            f"Predictor("
            f"model_type={self.summariser.model_type!r}, "
            f"strata={strata_repr}, "
            f"z_marginals_loaded={loaded})"
        )
