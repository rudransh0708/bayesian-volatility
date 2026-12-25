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
