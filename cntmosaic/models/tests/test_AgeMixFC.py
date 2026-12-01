import pytest
from jax.random import PRNGKey
from numpyro.infer.autoguide import AutoNormal

from ...dataloader import ContactSurveyLoader
from .._AgeMixFC import AgeMixFC
from ..numpyro.priors import PSpline2D
from .fixtures import single_coarse_large_sample


class TestNumPyroModel:

    def test_model_callable(self, single_coarse_large_sample):
        from numpyro.handlers import seed

        part_data, cnt_data, pop_data = single_coarse_large_sample
        dataloader = ContactSurveyLoader.from_containers(part_data, cnt_data, pop_data)
        model = AgeMixFC(dataloader, {"rate": PSpline2D(prior_type="global", M=5)}, likelihood="negbin")

        with seed(rng_seed=0):
            model.model(y=model.y)

    def test_print_model_shape(self, single_coarse_large_sample):
        part_data, cnt_data, pop_data = single_coarse_large_sample
        dataloader = ContactSurveyLoader.from_containers(part_data, cnt_data, pop_data)
        model = AgeMixFC(dataloader, {"rate": PSpline2D(prior_type="global", M=5)}, likelihood="negbin")

        model.print_model_shape()


class TestNumPyroInference:

    def test_svi(self, single_coarse_large_sample):
        part_data, cnt_data, pop_data = single_coarse_large_sample
        dataloader = ContactSurveyLoader.from_containers(part_data, cnt_data, pop_data)
        model = AgeMixFC(dataloader, {"rate": PSpline2D(prior_type="global", M=5)}, likelihood="negbin")

        guide = AutoNormal(model.model)
        model.run_inference_svi(PRNGKey(0), guide, num_steps=50, peak_lr=0.01)

        assert model._svi_result is not None
        assert model._svi_result.params is not None

    def test_mcmc(self, single_coarse_large_sample):
        part_data, cnt_data, pop_data = single_coarse_large_sample
        dataloader = ContactSurveyLoader.from_containers(part_data, cnt_data, pop_data)
        model = AgeMixFC(dataloader, {"rate": PSpline2D(prior_type="global", M=5)}, likelihood="negbin")

        model.run_inference_mcmc(PRNGKey(1), num_warmup=10, num_samples=10, num_chains=1)

        assert model._mcmc_result is not None
        samples = model._mcmc_result.get_samples()
        assert "baseline" in samples
        assert samples["baseline"].shape[0] == 10


def test_svi_replicate_records_mu(single_coarse_large_sample):
    import numpy as np

    part_data, cnt_data, pop_data = single_coarse_large_sample
    dataloader = ContactSurveyLoader.from_containers(part_data, cnt_data, pop_data)
    model = AgeMixFC(dataloader, {"rate": PSpline2D(prior_type="global", M=5)}, likelihood="negbin")
    model.run_inference_svi(PRNGKey(0), AutoNormal(model.model), num_steps=50, peak_lr=0.01)

    out = model.posterior_predictive_svi(
        PRNGKey(1), num_samples=3, replicate=True, return_sites=["obs", "mu"]
    )
    assert out["mu"].shape == (3, len(model.y))
    assert not np.array_equal(np.asarray(out["obs"][0]), np.asarray(model.y))
