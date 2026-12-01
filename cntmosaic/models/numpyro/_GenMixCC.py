"""NumPyro model mixin for GenMixCC."""

from typing import Optional

import jax.numpy as jnp
from jax.typing import ArrayLike

from .._math import inverse_clr, kron_sum_mode_1


class GenMixCCNumPyroMixin:
    """Carries ``sample_log_delta()`` and ``model()`` for GenMixCC."""

    def sample_log_delta(self) -> ArrayLike:
        import numpyro
        from numpyro.handlers import scope

        Omega = None
        for var, prior in self.priors.items():
            if var == "rate":
                continue
            with scope(prefix=var):
                if Omega is None:
                    Omega = prior.sample()
                else:
                    Omega = kron_sum_mode_1(Omega, prior.sample())

        delta = inverse_clr(Omega)
        return numpyro.deterministic(
            "log_delta", jnp.log(delta) - jnp.log(self.data.multipliers)
        )

    def model(
        self,
        y: Optional[ArrayLike] = None,
        cid: Optional[ArrayLike] = None,
        did: Optional[ArrayLike] = None,
        rid: Optional[ArrayLike] = None,
        flat_ix: Optional[ArrayLike] = None,
        flat_pixs: Optional[ArrayLike] = None,
        log_N: Optional[ArrayLike] = None,
        log_V: Optional[ArrayLike] = None,
    ) -> None:
        import numpyro
        from numpyro import distributions as dist
        from numpyro.handlers import plate, scope

        len_y = len(self.y) if y is None else len(y)
        cid = self.cid if cid is None else cid
        did = self.did if did is None else did
        flat_ix = self.data.flat_ix if flat_ix is None else flat_ix
        flat_pixs = self.data.flat_pixs if flat_pixs is None else flat_pixs
        log_N = self.log_N if log_N is None else log_N
        log_V = self.log_V if log_V is None else log_V
        rid = self.rid if hasattr(self, "rid") and rid is None else rid

        beta0 = numpyro.sample("baseline", dist.Normal(-self.log_P.mean(), 2.5))

        with scope(prefix="rate"):
            f = self.priors["rate"].sample()

        log_rate = numpyro.deterministic("log_rate", beta0 + f)

        log_delta = self.sample_log_delta()

        # Direct observation-level indexing — no logsumexp needed because both
        # participant and contact ages are already at coarse resolution.
        log_cint = (
            log_rate[cid, did]
            + log_delta[flat_ix, cid, did]
            + self.log_P[flat_pixs, did]
        )

        repeat_effect = self.hill.sample()[rid] if hasattr(self, "rid") else 0.0

        mu = numpyro.deterministic("mu", jnp.exp(log_cint + log_N + log_V + repeat_effect))

        if self.likelihood == "poisson":
            with plate("data", len_y):
                numpyro.sample("obs", dist.Poisson(rate=mu), obs=y)

        if self.likelihood == "negbin":
            inv_disp = numpyro.sample("inv_disp", dist.Exponential(1.0))
            with plate("data", len_y):
                numpyro.sample(
                    "obs",
                    dist.NegativeBinomial2(mean=mu, concentration=1.0 / inv_disp),
                    obs=y,
                )

        if self.likelihood == "gamma":
            inv_disp = numpyro.sample("inv_disp", dist.Exponential(1.0))
            with plate("data", len_y):
                numpyro.sample(
                    "obs",
                    dist.Gamma(
                        concentration=1.0 / inv_disp, rate=1.0 / (mu * inv_disp)
                    ),
                    obs=y,
                )

        if self.likelihood == "quasipoisson":
            from .distributions import QuasiPoisson

            with plate("data", len_y):
                numpyro.sample(
                    "obs",
                    QuasiPoisson(mu=mu, dispersion=self.quasi_dispersion),
                    obs=y,
                )

        if self.likelihood == "quasinegbin":
            from .distributions import QuasiNegBin

            inv_conc = numpyro.sample("inv_conc", dist.Exponential(1.0))
            with plate("data", len_y):
                numpyro.sample(
                    "obs",
                    QuasiNegBin(
                        mu=mu,
                        concentration=1.0 / inv_conc,
                        dispersion=self.quasi_dispersion,
                    ),
                    obs=y,
                )
