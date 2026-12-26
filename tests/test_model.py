import numpy as np
import pymc as pm

from src.model import build_model
from src.simulate import simulate_returns


def test_model_builds_with_finite_logp() -> None:
    returns, _ = simulate_returns(n_days=50)
    model = build_model(returns)

    free_names = {rv.name for rv in model.free_RVs}
    assert free_names == {"step_size", "nu_minus_two", "h0", "z"}
    assert pm.draw(model["h"], random_seed=0).shape == (50,)

    logp = model.compile_logp()(model.initial_point())
    assert np.isfinite(logp)


def test_step_size_prior_mean_can_be_changed() -> None:
    returns, _ = simulate_returns(n_days=10)
    draws = pm.draw(build_model(returns, step_size_mean=0.05)["step_size"],
                    draws=20_000, random_seed=0)
    np.testing.assert_allclose(draws.mean(), 0.05, rtol=0.05)
