from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .._types import StratumLabel  # noqa: F401
from ._Population import Population
from ._Stratification import Stratification


@dataclass
class _StratInfo:
    """Lightweight stratification info extracted from DataFrame."""

    name: str
    n_strata: int
    labels: list[str]


def _preprocess_population_df(
    df: pd.DataFrame,
    strat_var_cols: list[str] | None = None,
    age_col: str = "age",
    pop_col: str = "P",
) -> tuple[NDArray, NDArray, NDArray, list[_StratInfo]]:
    """
    Preprocess a population DataFrame into arrays needed for matrix generation.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing population sizes with columns for age,
        population size, and optionally stratification variables.
    strat_var_cols : list of str, optional
        Names of columns to use as stratification variables.
        If None, all columns except age_col and pop_col are used.
    age_col : str, default "age"
        Name of the column containing age values.
    pop_col : str, default "P"
        Name of the column containing population sizes.

    Returns
    -------
    ref_age_dist : NDArray
        Reference age distribution (population counts by age). Shape: (n_ages,)
    Q : NDArray
        Population proportion matrix Q[s, a] = P(stratum=s | age=a).
        Shape: (n_strata, n_ages)
    P : NDArray
        Population counts matrix P[s, a]. Shape: (n_strata, n_ages)
    strat_infos : list of _StratInfo
        Stratification metadata for each stratification variable.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    if age_col not in df.columns:
        raise ValueError(f"Age column '{age_col}' not found in DataFrame")
    if pop_col not in df.columns:
        raise ValueError(f"Population column '{pop_col}' not found in DataFrame")

    if strat_var_cols is None:
        strat_var_cols = [c for c in df.columns if c not in [age_col, pop_col]]

    for var in strat_var_cols:
        if var not in df.columns:
            raise ValueError(
                f"Stratification variable '{var}' not found in DataFrame"
            )

    ages = np.sort(df[age_col].unique())
    n_ages = len(ages)
    age_to_idx = {age: idx for idx, age in enumerate(ages)}

    if len(strat_var_cols) == 0:
        ref_age_dist = np.zeros(n_ages)
        for _, row in df.iterrows():
            age_idx = age_to_idx[row[age_col]]
            ref_age_dist[age_idx] = row[pop_col]

        Q = np.ones((1, n_ages))
        P = ref_age_dist[np.newaxis, :]
        return ref_age_dist, Q, P, []

    strat_categories = {var: sorted(df[var].unique()) for var in strat_var_cols}

    strat_infos = [
        _StratInfo(
            name=var,
            n_strata=len(strat_categories[var]),
            labels=strat_categories[var],
        )
        for var in strat_var_cols
    ]

    strat_tuples = list(product(*[strat_categories[var] for var in strat_var_cols]))
    n_strata = len(strat_tuples)
    strat_to_idx = {tup: idx for idx, tup in enumerate(strat_tuples)}

    P_matrix = np.zeros((n_strata, n_ages))
    for _, row in df.iterrows():
        age_idx = age_to_idx[row[age_col]]
        strat_tuple = tuple(row[var] for var in strat_var_cols)
        if strat_tuple in strat_to_idx:
            strat_idx = strat_to_idx[strat_tuple]
            P_matrix[strat_idx, age_idx] = row[pop_col]

    ref_age_dist = P_matrix.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        Q = P_matrix / ref_age_dist[np.newaxis, :]
        zero_pop_ages = ref_age_dist == 0
        if zero_pop_ages.any():
            Q[:, zero_pop_ages] = 1.0 / n_strata

    return ref_age_dist, Q, P_matrix, strat_infos


def _decode_stratum_index(
    stratum_idx: int, strat_infos: list[_StratInfo]
) -> list[int]:
    """
    Decode global stratum index into per-stratification category indices.

    For multiple stratifications with n_1, n_2, ..., n_J categories,
    stratum index s ∈ [0, n_1 \\times n_2 \\times ... \\times n_J) maps to
    (k_1, k_2, ..., k_J) where k_j \\in [0, n_j).

    Parameters
    ----------
    stratum_idx : int
        Global stratum index.
    strat_infos : list of _StratInfo
        Stratification metadata.

    Returns
    -------
    list of int
        Category indices [k_1, k_2, ..., k_J].
    """
    indices = []
    remaining = stratum_idx
    strides: list[int] = []
    stride = 1
    for info in reversed(strat_infos):
        strides.insert(0, stride)
        stride *= info.n_strata
    for j, info in enumerate(strat_infos):
        idx = remaining // strides[j]
        indices.append(idx)
        remaining = remaining % strides[j]
    return indices


def _stratum_label(
    stratum_idx: int, strat_infos: list[_StratInfo]
) -> str:
    """
    Get string label for a stratum index.

    For a single stratification, returns the label directly.
    For multiple stratifications, concatenates labels with underscore.

    Parameters
    ----------
    stratum_idx : int
        Global stratum index.
    strat_infos : list of _StratInfo
        Stratification metadata.

    Returns
    -------
    str
        Stratum label (e.g., "Male", "Male_Urban").
    """
    if len(strat_infos) == 0:
        return "All"
    if len(strat_infos) == 1:
        return strat_infos[0].labels[stratum_idx]
    indices = _decode_stratum_index(stratum_idx, strat_infos)
    return "_".join(strat_infos[j].labels[indices[j]] for j in range(len(strat_infos)))


class MatrixSampler:
    """
    Generate synthetic contact intensity matrices from setting templates.

    The baseline pattern is a random mixture of the household, school, work
    and community templates of Mistry et al. (2021). Stratified patterns are
    obtained by multiplying the baseline contact rates by smooth,
    stratum-specific deviations.

    There are three generation modes:

    - ``generate_single``: one baseline matrix for the whole population.
    - ``generate_full``: one matrix for every pair of strata ``(s, t)``.
    - ``generate_partial``: one matrix per stratum ``s`` with the whole
      population, i.e. the full matrices summed over the contact stratum.

    Parameters
    ----------
    templates : dict of str to NDArray
        Square template matrices with keys ``'household'``, ``'school'``,
        ``'work'`` and ``'community'``, all of the same shape ``(A, A)``.
        Use :func:`cntmosaic.datasets.load_template_patterns` to load the
        defaults.

    Attributes
    ----------
    templates : dict of str to NDArray
        The templates, each scaled to a mean marginal intensity of 1.
    n_ages : int
        Number of ages ``A``.

    Notes
    -----
    With population sizes ``P_a`` and ``P^s_a``:

    - Template mixture: ``T = v_H T_H + v_S T_S + v_W T_W + v_C T_C`` with
      ``v ~ Dirichlet(1, 1, 1, 1)``, and ``M = c T``.
    - Reciprocity: ``M~ = (M + P^{-1} M^T P) / 2``, so that
      ``P_a m~_{a,b} = P_b m~_{b,a}``. Baseline rates ``gamma = M~ P^{-1}``.
    - Deviations: ``D^{k,l} = exp(eta_j E^{k,l})`` per stratification
      variable, combined as ``d^{s,t} = prod_j D^{k_j(s), l_j(t)}`` and
      normalised to ``delta^{s,t}`` so that
      ``sum_{s,t} delta^{s,t}_{a,b} Q^s_a Q^t_b = 1``.
    - Full intensities: ``m^{s,t}_{a,b} = gamma_{a,b} delta^{s,t}_{a,b} P^t_b``.
    - Partial intensities: ``m^{s,.}_{a,b} = sum_t m^{s,t}_{a,b}``.

    References
    ----------
    Mistry, D., Litvinova, M., Pastore y Piontti, A., et al. (2021).
    Inferring high-resolution human mixing patterns for disease modeling.
    Nature Communications, 12(1), 323.

    Examples
    --------
    >>> import numpy as np
    >>> from cntmosaic.datasets import load_template_patterns
    >>> from cntmosaic.sim import MatrixSampler, Population, Stratification
    >>> templates = load_template_patterns("United_States", max_age=4)
    >>> ms = MatrixSampler(templates)
    >>> ref_age_dist = np.array([1000, 1500, 2000, 1800, 1200])
    >>> gender = Stratification("gender", 2, ref_age_dist,
    ...                         labels=["Male", "Female"], seed=42)
    >>> pop = Population(gender)
    >>> M_single = ms.generate_single(pop, mean_intensity=15.0, seed=123)
    >>> list(M_single)
    ['All->All']
    >>> M_full = ms.generate_full(pop, mean_intensity=15.0, seed=123)
    >>> list(M_full)
    ['Male->Male', 'Male->Female', 'Female->Male', 'Female->Female']
    >>> M_partial = ms.generate_partial(pop, mean_intensity=15.0, seed=123)
    >>> list(M_partial)
    ['Male->All', 'Female->All']
    """

    REQUIRED_TEMPLATES = {"household", "school", "work", "community"}

    def __init__(self, templates: dict[str, NDArray]):
        """
        Initialize generator with contact pattern templates.

        Parameters
        ----------
        templates : dict of NDArray
            Must contain keys: 'household', 'school', 'work', 'community'.
            Each matrix should be A\\timesA where A is the number of age groups.
            Use cntmosaic.datasets.load_template_patterns() to load default templates.

        Raises
        ------
        TypeError
            If templates is not a dictionary.
        ValueError
            If required templates are missing or have inconsistent shapes.
        """
        self._validate_templates(templates)
        self.templates = self._normalize_templates(templates)
        self.n_ages = list(self.templates.values())[0].shape[0]

    def _validate_templates(self, templates: dict[str, NDArray]) -> None:
        """
        Validate template structure.

        Checks:
        1. templates is a dictionary
        2. All required templates present
        3. All templates have same shape
        4. Templates are square matrices
        """
        if not isinstance(templates, dict):
            raise TypeError("templates must be a dictionary")

        missing = self.REQUIRED_TEMPLATES - set(templates.keys())
        if missing:
            raise ValueError(f"Missing required templates: {missing}")

        shapes = [t.shape for t in templates.values()]
        if len(set(shapes)) > 1:
            raise ValueError(f"All templates must have same shape. Got: {shapes}")

        first_shape = shapes[0]
        if first_shape[0] != first_shape[1]:
            raise ValueError(
                f"Templates must be square matrices. Got shape: {first_shape}"
            )

    def _normalize_templates(self, templates: dict[str, NDArray]) -> dict[str, NDArray]:
        """
        Normalize templates so average marginal intensity equals 1.

        For each template T, computes: T̄ = T / (A^{-1} \\sum_a \\sum_b t_{a,b})
        """
        normalized = {}
        for name, T in templates.items():
            A = T.shape[0]
            mean_intensity = T.sum() / A
            normalized[name] = T / mean_intensity if mean_intensity > 0 else T
        return normalized

    def _preprocess_df(
        self,
        df: pd.DataFrame,
        strat_var_cols: list[str] | None = None,
        age_col: str = "age",
        pop_col: str = "P",
    ) -> tuple[NDArray, NDArray, NDArray, list[_StratInfo]]:
        """Preprocess a population DataFrame; see `_preprocess_population_df`."""
        return _preprocess_population_df(df, strat_var_cols, age_col, pop_col)

    # ── Stratum index / label helpers ─────────────────────────────────────────

    @staticmethod
    def _strats_to_infos(strats: list[Stratification]) -> list[_StratInfo]:
        """Convert Stratification objects to lightweight _StratInfo records."""
        return [_StratInfo(name=s.name, n_strata=s.n_strata, labels=s.labels) for s in strats]

    def _decode_stratum_index(
        self, stratum_idx: int, strat_infos: list[_StratInfo]
    ) -> list[int]:
        """Decode a global stratum index; see module-level `_decode_stratum_index`."""
        return _decode_stratum_index(stratum_idx, strat_infos)

    def _get_stratum_label(
        self, stratum_idx: int, strat_infos: list[_StratInfo]
    ) -> str:
        """Label of a stratum index; see `_stratum_label`."""
        return _stratum_label(stratum_idx, strat_infos)

    # ── Template mixing and reciprocity ───────────────────────────────────────

    def _sample_mixture_weights(self, rng: np.random.Generator) -> NDArray:
        """
        Sample mixing weights from Dirichlet(1,1,1,1).

        Returns
        -------
        NDArray
            Array [υ^h, υ^s, υ^w, υ^c] of shape (4,)
        """
        return rng.dirichlet(np.ones(4))

    def _create_mixed_pattern(
        self, weights: NDArray, order: list[str] | None = None
    ) -> NDArray:
        """
        Create mixed contact pattern from templates.

        T = υ^h T^h + υ^s T^s + υ^w T^w + υ^c T^c

        Parameters
        ----------
        weights : NDArray
            Mixing weights [υ^h, υ^s, υ^w, υ^c]
        order : list of str, optional
            Order of templates. Default: ['household', 'school', 'work', 'community']

        Returns
        -------
        NDArray
            Mixed template pattern (A, A)
        """
        if order is None:
            order = ["household", "school", "work", "community"]

        return sum(weights[i] * self.templates[name] for i, name in enumerate(order))

    def _enforce_reciprocity(self, M: NDArray, P_diag: NDArray) -> NDArray:
        """
        Enforce reciprocity condition: PM = (PM)^T

        Applies: M̃ = ½(M + P^{-1} M^T P)

        Parameters
        ----------
        M : NDArray
            Contact intensity matrix (A, A)
        P_diag : NDArray
            Diagonal population matrix (A, A) or population vector (A,)

        Returns
        -------
        NDArray
            Reciprocal matrix M̃ (A, A)
        """
        if P_diag.ndim == 1:
            P_diag = np.diag(P_diag)

        P_inv = np.linalg.inv(P_diag)
        return 0.5 * (M + P_inv @ M.T @ P_diag)

    # ── Deviation matrix helpers ───────────────────────────────────────────────

    def _generate_deviation_matrix(
        self,
        strat_idx_pair: tuple[int, int],
        eta: float,
        rng: np.random.Generator,
        assortativity: float = 0.0,
        intra_group: bool = False,
    ) -> NDArray:
        """
        Generate deviation matrix D^{k,l} for a stratification category pair.

        Process:
        1. Sample template mixture T^{k,l}
        2. Center in log-space: E^{k,l}_{a,b} = log T^{k,l}_{a,b} - mean(log T^{k,l})
        3. Apply scaling: D^{k,l} = exp(η E^{k,l})
        4. Enforce reciprocity on diagonal/off-diagonal pairs

        Parameters
        ----------
        strat_idx_pair : tuple of int
            Category indices (k, l) within a single stratification variable
        eta : float
            Deviation strength parameter (0 = no deviation, higher = stronger)
        rng : np.random.Generator
            Random number generator

        Returns
        -------
        NDArray
            Deviation matrix D^{k,l} (A, A)
        """
        k, ell = strat_idx_pair

        weights = self._sample_mixture_weights(rng)
        T = self._create_mixed_pattern(weights)

        log_T = np.log(T + 1e-10)
        mean_log_T = log_T.mean()
        E = log_T - mean_log_T

        D = np.exp(eta * E + assortativity * intra_group)

        is_diagonal = k == ell
        D = self._enforce_deviation_reciprocity(D, is_diagonal)

        return D

    def _enforce_deviation_reciprocity(self, D: NDArray, is_diagonal: bool) -> NDArray:
        """
        Enforce reciprocity on deviation matrix.

        For diagonal blocks (k=k): D[a,b] ← sqrt(D[a,b] \\times D[b,a])
        For off-diagonal blocks (k≠l): handled via pairing D^{k,l} and D^{l,k}

        Parameters
        ----------
        D : NDArray
            Deviation matrix (A, A)
        is_diagonal : bool
            Whether this is a diagonal block (same category)

        Returns
        -------
        NDArray
            Reciprocal deviation matrix (A, A)
        """
        if is_diagonal:
            D = np.sqrt(D * D.T)
        return D

    def _combine_deviations(self, deviation_list: list[NDArray]) -> NDArray:
        """
        Combine deviations across multiple stratification variables.

        d^{s,t}_{a,b} = ∏_j D^{k_j(s), l_j(t)}_{a,b}

        Parameters
        ----------
        deviation_list : list of NDArray
            List of deviation matrices [D^{k_1(s), l_1(t)}, D^{k_2(s), l_2(t)}, ...]

        Returns
        -------
        NDArray
            Combined deviation d^{s,t} (A, A)
        """
        combined = np.ones((self.n_ages, self.n_ages))
        for D in deviation_list:
            combined *= D
        return combined

    def _normalize_deviations(
        self,
        d_all: dict[tuple[int, int], NDArray],
        Q: NDArray,
    ) -> dict[tuple[int, int], NDArray]:
        """
        Normalize deviations using population proportions.

        \\delta^{s,t}_{a,b} = d^{s,t}_{a,b} / \\sum_{u,v} d^{u,v}_{a,b} S^{u,v}_{a,b}

        where S^{s,t}_{a,b} = (P^s_a / P_a) \\times (P^t_b / P_b) = Q[s,a] \\times Q[t,b]

        Parameters
        ----------
        d_all : dict
            Combined deviation matrices {(s,t): d^{s,t}}
        Q : NDArray
            Population proportion matrix (n_strata, n_ages)
            Q[s,a] = P(stratum s | age a)

        Returns
        -------
        dict
            Normalized deviation matrices {(s,t): \\delta^{s,t}}
        """
        n_strata = Q.shape[0]

        d_array = np.zeros((n_strata, n_strata, self.n_ages, self.n_ages))
        for s in range(n_strata):
            for t in range(n_strata):
                d_array[s, t, :, :] = d_all[(s, t)]

        # S[u, v, a, b] = Q[u, a] * Q[v, b]
        S = Q[:, None, :, None] * Q[None, :, None, :]

        denominator = (d_array * S).sum(axis=(0, 1))  # (n_ages, n_ages)
        delta_array = d_array / denominator[None, None, :, :]

        return {(s, t): delta_array[s, t, :, :] for s in range(n_strata) for t in range(n_strata)}

    # ── Core array-level generators ───────────────────────────────────────────

    def _generate_single_arrays(
        self,
        ref_age_dist: NDArray,
        mean_intensity: float,
        rng: np.random.Generator,
    ) -> dict[str, NDArray]:
        """Generate a single baseline contact matrix from population arrays."""
        weights = self._sample_mixture_weights(rng)
        M = self._create_mixed_pattern(weights) * mean_intensity
        M = self._enforce_reciprocity(M, np.diag(ref_age_dist))
        return {"All->All": M}

    def _generate_partial_arrays(
        self,
        ref_age_dist: NDArray,
        Q: NDArray,
        P_matrix: NDArray,
        strat_infos: list[_StratInfo],
        mean_intensity: float,
        rng: np.random.Generator,
    ) -> dict[str, NDArray]:
        """Sum the full matrices over the contact stratum: m^{s,.} = sum_t m^{s,t}."""
        M_full = self._generate_full_arrays(
            ref_age_dist, Q, P_matrix, strat_infos, mean_intensity, 0.0, rng
        )
        if len(strat_infos) == 0:
            return M_full

        M_partial: dict[str, NDArray] = {}
        for key, M in M_full.items():
            source = key.split("->")[0]
            M_partial[f"{source}->All"] = M_partial.get(f"{source}->All", 0.0) + M
        return M_partial

    def _generate_full_arrays(
        self,
        ref_age_dist: NDArray,
        Q: NDArray,
        P_matrix: NDArray,
        strat_infos: list[_StratInfo],
        mean_intensity: float,
        assortativity: float,
        rng: np.random.Generator,
    ) -> dict[str, NDArray]:
        """Generate all pairwise stratum contact matrices from population arrays."""
        P_global_diag = np.diag(ref_age_dist)

        weights = self._sample_mixture_weights(rng)
        M_baseline = self._create_mixed_pattern(weights) * mean_intensity
        M_baseline = self._enforce_reciprocity(M_baseline, P_global_diag)

        if len(strat_infos) == 0:
            return {"All->All": M_baseline}

        Gamma_baseline = M_baseline @ np.linalg.inv(P_global_diag)
        n_strata = Q.shape[0]

        eta_values = {info.name: rng.uniform(0, 1) for info in strat_infos}

        deviation_matrices_by_strat: dict[str, dict[tuple[int, int], NDArray]] = {}
        for info in strat_infos:
            eta = eta_values[info.name]
            dev_dict: dict[tuple[int, int], NDArray] = {}
            generated_pairs: set[tuple[int, int]] = set()

            for k in range(info.n_strata):
                for ell in range(info.n_strata):
                    if (k, ell) in generated_pairs:
                        continue
                    if k == ell:
                        D = self._generate_deviation_matrix(
                            (k, ell), eta, rng, assortativity, True
                        )
                        dev_dict[(k, ell)] = D
                        generated_pairs.add((k, ell))
                    else:
                        D_kl = self._generate_deviation_matrix((k, ell), eta, rng)
                        dev_dict[(k, ell)] = D_kl
                        dev_dict[(ell, k)] = D_kl.T
                        generated_pairs.add((k, ell))
                        generated_pairs.add((ell, k))

            deviation_matrices_by_strat[info.name] = dev_dict

        d_all: dict[tuple[int, int], NDArray] = {}
        for s in range(n_strata):
            for t in range(n_strata):
                if len(strat_infos) == 1:
                    s_indices, t_indices = [s], [t]
                else:
                    s_indices = self._decode_stratum_index(s, strat_infos)
                    t_indices = self._decode_stratum_index(t, strat_infos)
                d_all[(s, t)] = self._combine_deviations([
                    deviation_matrices_by_strat[info.name][(s_indices[j], t_indices[j])]
                    for j, info in enumerate(strat_infos)
                ])

        delta_all = self._normalize_deviations(d_all, Q)

        M_full: dict[str, NDArray] = {}
        for s in range(n_strata):
            for t in range(n_strata):
                P_t = np.diag(P_matrix[t, :])
                label_s = self._get_stratum_label(s, strat_infos)
                label_t = self._get_stratum_label(t, strat_infos)
                M_full[f"{label_s}->{label_t}"] = (Gamma_baseline * delta_all[(s, t)]) @ P_t

        return M_full

    # ── Public generation methods ──────────────────────────────────────────────

    def generate_single(
        self,
        popcon: Population,
        mean_intensity: float = 15.0,
        seed: int | None = None,
    ) -> dict[str, NDArray]:
        """
        Generate global baseline contact intensity matrix (unstratified).

        Creates a single contact matrix representing average contact patterns
        across the entire population, ignoring stratifications.

        Process:
        1. Sample mixture weights from Dirichlet(1,1,1,1)
        2. Create mixed template pattern T
        3. Scale by mean intensity: M = C \\times T
        4. Enforce reciprocity: M̃ = ½(M + P^{-1} M^T P)

        Parameters
        ----------
        popcon : Population
            Population structure (stratifications are ignored for baseline)
        mean_intensity : float, default=15.0
            Average marginal contact intensity C
        seed : int, optional
            Random seed for reproducibility

        Returns
        -------
        dict
            Dictionary with single key "All->All" mapping to contact intensity matrix M (A, A)
            Element M[a,b] = expected contact intensity from age a to age b

        Examples
        --------
        >>> from cntmosaic.datasets import load_template_patterns
        >>> from cntmosaic.sim import Stratification, Population, MatrixSampler
        >>> import numpy as np

        >>> templates = load_template_patterns('United_States', max_age=10)
        >>> ms = MatrixSampler(templates)

        >>> ref_age_dist = np.array([1000, 1500, 2000])
        >>> gender_strat = Stratification('gender', 2, ref_age_dist, seed=42)
        >>> pop = Population(gender_strat)

        >>> M_dict = ms.generate_single(pop, mean_intensity=15.0, seed=123)
        >>> M_dict.keys()
        dict_keys(['All->All'])
        >>> M_dict['All->All'].shape
        (3, 3)
        """
        rng = np.random.default_rng(seed)
        return self._generate_single_arrays(popcon.ref_age_dist, mean_intensity, rng)

    def generate_single_from_df(
        self,
        df: pd.DataFrame,
        mean_intensity: float = 15.0,
        seed: int | None = None,
        age_col: str = "age",
        pop_col: str = "P",
    ) -> dict[str, NDArray]:
        """
        Generate global baseline contact intensity matrix from a DataFrame.

        This is an alternative to `generate_single` that accepts a pandas
        DataFrame directly instead of a Population.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing population sizes with columns for age and
            population size.
        mean_intensity : float, default=15.0
            Average marginal contact intensity C.
        seed : int, optional
            Random seed for reproducibility.
        age_col : str, default "age"
            Name of the column containing age values.
        pop_col : str, default "P"
            Name of the column containing population sizes.

        Returns
        -------
        dict
            Dictionary with single key "All->All" mapping to contact intensity
            matrix M (A, A).

        Examples
        --------
        >>> import pandas as pd
        >>> from cntmosaic.sim import MatrixSampler
        >>> from cntmosaic.datasets import load_template_patterns

        >>> templates = load_template_patterns('United_States', max_age=10)
        >>> ms = MatrixSampler(templates)

        >>> df_pop = pd.DataFrame({
        ...     'age': [0, 1, 2],
        ...     'P': [1000, 1500, 2000]
        ... })
        >>> M_dict = ms.generate_single_from_df(df_pop, mean_intensity=15.0, seed=123)
        >>> M_dict['All->All'].shape
        (3, 3)
        """
        rng = np.random.default_rng(seed)
        ref_age_dist, _, _, _ = self._preprocess_df(
            df, strat_var_cols=[], age_col=age_col, pop_col=pop_col
        )
        return self._generate_single_arrays(ref_age_dist, mean_intensity, rng)

    def generate_partial(
        self,
        popcon: Population,
        mean_intensity: float = 15.0,
        seed: int | None = None,
    ) -> dict[str, NDArray]:
        """
        Generate partially stratified contact matrices.

        Each matrix gives the contacts of one stratum with the whole
        population, whatever the stratum of the contact. It is the sum of the
        fully stratified matrices over the contact stratum,
        ``m^{s,.}_{a,b} = sum_t m^{s,t}_{a,b}``.

        Parameters
        ----------
        popcon : Population
            Stratified population.
        mean_intensity : float, default 15.0
            Mean marginal contact intensity of the baseline matrix.
        seed : int, optional
            Random seed.

        Returns
        -------
        dict of str to NDArray
            ``{"<s>->All": m^{s,.}}``, one ``(A, A)`` matrix per stratum.

        Notes
        -----
        The full matrices are those of :meth:`generate_full` with the same
        ``seed`` and ``assortativity=0``, so the two methods describe the same
        population. Summed over strata, the partial matrices return the
        baseline: ``sum_s P^s_a m^{s,.}_{a,b} = P_a m~_{a,b}``.

        Examples
        --------
        >>> import numpy as np
        >>> from cntmosaic.datasets import load_template_patterns
        >>> from cntmosaic.sim import MatrixSampler, Population, Stratification
        >>> ms = MatrixSampler(load_template_patterns("United_States", max_age=2))
        >>> gender = Stratification("gender", 2, np.array([1000, 1500, 2000]),
        ...                         labels=["Male", "Female"], seed=42)
        >>> pop = Population(gender)
        >>> M_partial = ms.generate_partial(pop, mean_intensity=15.0, seed=123)
        >>> list(M_partial)
        ['Male->All', 'Female->All']
        >>> M_full = ms.generate_full(pop, mean_intensity=15.0, seed=123)
        >>> np.allclose(M_partial["Male->All"],
        ...             M_full["Male->Male"] + M_full["Male->Female"])
        True
        """
        rng = np.random.default_rng(seed)
        strats = [popcon.strats] if isinstance(popcon.strats, Stratification) else popcon.strats
        strat_infos = self._strats_to_infos(strats)
        return self._generate_partial_arrays(
            popcon.ref_age_dist, popcon.Q, popcon.P, strat_infos, mean_intensity, rng
        )

    def generate_partial_from_df(
        self,
        df: pd.DataFrame,
        strat_var_cols: list[str] | None = None,
        mean_intensity: float = 15.0,
        seed: int | None = None,
        age_col: str = "age",
        pop_col: str = "P",
    ) -> dict[str, NDArray]:
        """
        Generate partially stratified contact matrices from a DataFrame.

        Same as :meth:`generate_partial`, but the population is given as a
        long-form DataFrame instead of a :class:`Population`.

        Parameters
        ----------
        df : pd.DataFrame
            Population sizes, one row per age and stratum.
        strat_var_cols : list of str, optional
            Columns that define the strata. By default, every column other
            than ``age_col`` and ``pop_col``.
        mean_intensity : float, default 15.0
            Mean marginal contact intensity of the baseline matrix.
        seed : int, optional
            Random seed.
        age_col : str, default "age"
            Column with the ages.
        pop_col : str, default "P"
            Column with the population sizes.

        Returns
        -------
        dict of str to NDArray
            ``{"<s>->All": m^{s,.}}``, one ``(A, A)`` matrix per stratum.

        Examples
        --------
        >>> import pandas as pd
        >>> from cntmosaic.datasets import load_template_patterns
        >>> from cntmosaic.sim import MatrixSampler
        >>> ms = MatrixSampler(load_template_patterns("United_States", max_age=2))
        >>> df_pop = pd.DataFrame({
        ...     "age": [0, 0, 1, 1, 2, 2],
        ...     "gender": ["Male", "Female"] * 3,
        ...     "P": [500, 500, 750, 750, 1000, 1000],
        ... })
        >>> M_partial = ms.generate_partial_from_df(
        ...     df_pop, strat_var_cols=["gender"], mean_intensity=15.0, seed=123
        ... )
        >>> list(M_partial)
        ['Female->All', 'Male->All']
        """
        rng = np.random.default_rng(seed)
        ref_age_dist, Q, P_matrix, strat_infos = self._preprocess_df(
            df, strat_var_cols=strat_var_cols, age_col=age_col, pop_col=pop_col
        )
        return self._generate_partial_arrays(
            ref_age_dist, Q, P_matrix, strat_infos, mean_intensity, rng
        )

    def generate_full(
        self,
        popcon: Population,
        mean_intensity: float = 15.0,
        assortativity: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, NDArray]:
        """
        Generate full stratified contact matrices for all stratum pairs.

        Creates contact patterns for every possible pair of strata, capturing
        heterogeneous mixing patterns between different population groups.

        Process:
        1. Generate baseline matrix and rate matrix
        2. Sample eta ~ Uniform(0,1) for each stratification variable
        3. Generate deviation matrices D^{k,l} for each stratification
        4. Combine deviations: d^{s,t} = ∏_j D^{k_j(s), l_j(t)}
        5. Normalize deviations: \\delta^{s,t} using population proportions
        6. Compute stratified intensities: m^{s,t} = \\gamma \\delta^{s,t} P^t

        Parameters
        ----------
        popcon : Population
            Population structure with stratifications
        mean_intensity : float, default=15.0
            Average marginal contact intensity
        assortativity : float, default=0.0
            Controls the strength of preferential within-stratum mixing.
            Higher values increase contact intensity for same-stratum pairs
            (s = t) relative to cross-stratum pairs.
        seed : int, optional
            Random seed for reproducibility

        Returns
        -------
        dict
            Maps "source_label->target_label" to contact intensity matrix
            {"label_s->label_t": M^{s,t}} where M^{s,t}[a,b] is intensity from age a in
            stratum s to age b in stratum t

        Examples
        --------
        >>> templates = load_template_patterns('United_States', max_age=10)
        >>> ms = MatrixSampler(templates)

        >>> ref_age_dist = np.array([1000, 1500, 2000])
        >>> gender_strat = Stratification('gender', 2, ref_age_dist, labels=['Male', 'Female'], seed=42)
        >>> pop = Population(gender_strat)

        >>> M_full = ms.generate_full(pop, mean_intensity=15.0, seed=123)
        >>> list(M_full.keys())
        ['Male->Male', 'Male->Female', 'Female->Male', 'Female->Female']
        >>> M_full['Male->Female'].shape
        (3, 3)

        Notes
        -----
        The full generation enforces:
        - Reciprocity: \\gamma^{s,t} P^t = (\\gamma^{t,s} P^s)^T
        - Weighted normalization: \\sum_{s,t} \\delta^{s,t} Q^s ⊗ Q^t = 1
        """
        rng = np.random.default_rng(seed)
        strats = [popcon.strats] if isinstance(popcon.strats, Stratification) else popcon.strats
        strat_infos = self._strats_to_infos(strats)
        return self._generate_full_arrays(
            popcon.ref_age_dist, popcon.Q, popcon.P, strat_infos, mean_intensity, assortativity, rng
        )

    def generate_full_from_df(
        self,
        df: pd.DataFrame,
        strat_var_cols: list[str] | None = None,
        mean_intensity: float = 15.0,
        assortativity: float = 0.0,
        seed: int | None = None,
        age_col: str = "age",
        pop_col: str = "P",
    ) -> dict[str, NDArray]:
        """
        Generate full stratified contact matrices from a DataFrame.

        This is an alternative to `generate_full` that accepts a pandas
        DataFrame directly instead of a Population.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing population sizes with columns for age,
            population size, and stratification variables.
        strat_var_cols : list of str, optional
            Names of columns to use as stratification variables.
            If None, all columns except age_col and pop_col are used.
        mean_intensity : float, default=15.0
            Average marginal contact intensity.
        assortativity : float, default=0.0
            Controls the strength of preferential within-stratum mixing.
            Higher values increase contact intensity for same-stratum pairs
            (s = t) relative to cross-stratum pairs.
        seed : int, optional
            Random seed for reproducibility.
        age_col : str, default "age"
            Name of the column containing age values.
        pop_col : str, default "P"
            Name of the column containing population sizes.

        Returns
        -------
        dict
            Maps "source_label->target_label" to contact intensity matrix.

        Examples
        --------
        >>> import pandas as pd
        >>> from cntmosaic.sim import MatrixSampler
        >>> from cntmosaic.datasets import load_template_patterns

        >>> templates = load_template_patterns('United_States', max_age=10)
        >>> ms = MatrixSampler(templates)

        >>> df_pop = pd.DataFrame({
        ...     'age': [0, 0, 1, 1, 2, 2],
        ...     'gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
        ...     'P': [500, 500, 750, 750, 1000, 1000]
        ... })
        >>> M_full = ms.generate_full_from_df(
        ...     df_pop, strat_var_cols=['gender'], mean_intensity=15.0, seed=123
        ... )
        >>> sorted(M_full.keys())
        ['Female->Female', 'Female->Male', 'Male->Female', 'Male->Male']
        """
        rng = np.random.default_rng(seed)
        ref_age_dist, Q, P_matrix, strat_infos = self._preprocess_df(
            df, strat_var_cols=strat_var_cols, age_col=age_col, pop_col=pop_col
        )
        return self._generate_full_arrays(
            ref_age_dist, Q, P_matrix, strat_infos, mean_intensity, assortativity, rng
        )
