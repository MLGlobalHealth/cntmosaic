from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import List, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ._Stratification import Stratification


@dataclass
class Population:
    """
    Joint stratified population built from one or more Stratification objects.

    For a single Stratification the population sizes are taken from it
    directly. For several Stratifications, the joint proportions are the
    product of the per-variable proportions (the variables are independent
    given age), and the joint population sizes are these proportions times
    the shared reference population, rounded to integers.

    All derived quantities come from the rounded sizes ``P``, so that
    ``ref_age_dist`` is the total over strata and ``Q * ref_age_dist == P``.

    Parameters
    ----------
    strats : Stratification or list of Stratification
        One or more stratification variables. A list must share the same
        ``ref_age_dist``.

    Attributes
    ----------
    P : NDArray of int, shape (n_strata, n_ages)
        Population size of each stratum at each age.
    ref_age_dist : NDArray of float, shape (n_ages,)
        Total population size at each age, ``P.sum(axis=0)``. Because of
        rounding, this can differ slightly from the ``ref_age_dist`` given to
        the Stratification objects.
    Q : NDArray of float, shape (n_strata, n_ages)
        Share of each stratum at each age, ``P / ref_age_dist``. Each column
        sums to 1.
    coord_labels : list
        Stratum labels for each combination. A flat ``list[str]`` in the
        single-strat case; a ``list[tuple[str, ...]]`` in the multi-strat case.
    coord_codes : list
        Stratum integer codes for each combination. Matches the structure of
        ``coord_labels``.
    """

    strats: Union[Stratification, List[Stratification]]

    coord_labels: list = field(init=False, repr=False)
    coord_codes: list = field(init=False, repr=False)

    _input_ref: NDArray = field(init=False, repr=False)
    _Q: NDArray | None = field(default=None, init=False, repr=False)
    _P: NDArray | None = field(default=None, init=False, repr=False)
    _df_Q: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _df_P: pd.DataFrame | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if isinstance(self.strats, list):
            ref = self.strats[0].ref_age_dist
            for i, strat in enumerate(self.strats[1:], start=1):
                if not np.array_equal(strat.ref_age_dist, ref):
                    raise ValueError(
                        f"All stratifications must share the same ref_age_dist; "
                        f"strats[{i}] differs from strats[0]."
                    )
            self._input_ref = np.asarray(ref)
            self.coord_labels = list(product(*[strat.labels for strat in self.strats]))
            self.coord_codes = list(product(*[strat.codes for strat in self.strats]))
        else:
            self._input_ref = np.asarray(self.strats.ref_age_dist)
            self.coord_labels = self.strats.labels
            self.coord_codes = self.strats.codes

    def sample(self, seed: int | None = None) -> None:
        """
        Resample all stratified age distributions and clear cached arrays.

        Delegates to each child :class:`Stratification`'s ``sample()`` method,
        then invalidates this instance's cached Q, P, and DataFrame views.

        Parameters
        ----------
        seed : int | None, optional
            Random seed forwarded to every child Stratification.
        """
        strats = self.strats if isinstance(self.strats, list) else [self.strats]
        for strat in strats:
            strat.sample(seed)
        self._Q = None
        self._P = None
        self._df_Q = None
        self._df_P = None

    def _Q_product(self) -> NDArray:
        """Joint proportions as the product of the per-variable proportions."""
        grid_size = math.prod(strat.n_strata for strat in self.strats)
        Q = np.ones((grid_size, self._input_ref.shape[0]))
        for s, code_tuple in enumerate(self.coord_codes):
            for j, code in enumerate(code_tuple):
                Q[s, :] *= self.strats[j].Q[code, :]
        return Q

    @property
    def ref_age_dist(self) -> NDArray:
        """
        Total population size at each age, summed over strata.

        Returns
        -------
        NDArray of float, shape (n_ages,)
            ``P.sum(axis=0)``.

        Raises
        ------
        ValueError
            If the total is zero at some age, i.e. every stratum rounds to
            zero there. The reference population is then too small to stratify.
        """
        total = self.P.sum(axis=0).astype(float)
        zero_ages = np.flatnonzero(total == 0)
        if zero_ages.size > 0:
            raise ValueError(
                "Reference population too small to stratify: every stratum "
                f"rounds to zero at age indices {zero_ages.tolist()}."
            )
        return total

    @property
    def Q(self) -> NDArray:
        """
        Share of each stratum at each age.

        Returns
        -------
        NDArray of float, shape (n_strata, n_ages)
            ``P / ref_age_dist``. Each column sums to 1.
        """
        if isinstance(self.strats, Stratification):
            return self.P / self.ref_age_dist[np.newaxis, :]

        if self._Q is None:
            self._Q = self.P / self.ref_age_dist[np.newaxis, :]
        return self._Q

    @property
    def df_Q(self) -> pd.DataFrame:
        """Population proportion as a long-form DataFrame."""
        if isinstance(self.strats, Stratification):
            return self.strats.df_Q

        if self._df_Q is not None:
            return self._df_Q

        n_combos = len(self.coord_labels)
        n_ages = self.Q.shape[1]
        strat_cols = {
            self.strats[j].name: np.repeat(
                [lbl[j] for lbl in self.coord_labels], n_ages
            )
            for j in range(len(self.strats))
        }
        self._df_Q = pd.DataFrame(
            {
                "age": np.tile(np.arange(n_ages), n_combos),
                **strat_cols,
                "Q": self.Q.ravel(),
            }
        )
        return self._df_Q

    @property
    def P(self) -> NDArray:
        """
        Population size of each stratum at each age.

        Returns
        -------
        NDArray of int, shape (n_strata, n_ages)
            For a single Stratification, its own ``P``. For several, the
            product of the per-variable proportions times the shared
            reference population, rounded to integers.
        """
        if isinstance(self.strats, Stratification):
            return self.strats.P

        if self._P is None:
            # A variable with no population at some age has NaN shares there.
            Q = np.nan_to_num(self._Q_product(), nan=0.0)
            self._P = np.round(Q * self._input_ref[np.newaxis, :]).astype(int)
        return self._P

    @property
    def df_P(self) -> pd.DataFrame:
        """Population size as a long-form DataFrame."""
        if isinstance(self.strats, Stratification):
            return self.strats.df_P

        if self._df_P is not None:
            return self._df_P

        n_combos = len(self.coord_labels)
        n_ages = self.P.shape[1]
        strat_cols = {
            self.strats[j].name: np.repeat(
                [lbl[j] for lbl in self.coord_labels], n_ages
            )
            for j in range(len(self.strats))
        }
        self._df_P = pd.DataFrame(
            {
                "age": np.tile(np.arange(n_ages), n_combos),
                **strat_cols,
                "P": self.P.ravel(),
            }
        )
        return self._df_P
