"""PyMC stochastic volatility model."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt


def build_model(returns: np.ndarray, step_size_mean: float = 0.1) -> pm.Model:
    """Build a stochastic volatility model for daily returns.

    The model is::

        step_size     ~ Exponential(mean=0.1)
        nu_minus_two  ~ Exponential(mean=10),   nu = 2 + nu_minus_two
        h[0]          ~ Normal(log(0.01), 1)
        h[t]          ~ Normal(h[t-1], step_size)      for t = 1, ..., n - 1
        returns[t]    ~ StudentT(nu, mu=0, sigma=exp(h[t]))

    The random walk is written in non-centred form: the sampler works with
    standard normal ``z`` values, and ``h`` is built as
    ``h[t] = h[0] + step_size * (z[1] + ... + z[t])``. This describes the same
    model as ``pm.GaussianRandomWalk`` but samples much better, because
    ``z`` does not depend on ``step_size``.

    Parameters
    ----------
    returns : np.ndarray
        Observed daily returns, shape ``(n_days,)``.
    step_size_mean : float
        Mean of the Exponential prior on ``step_size``. The main model uses
        0.1; other values are only for checking prior sensitivity.

    Returns
    -------
    pm.Model
        The model, ready for sampling.
    """
    n_days = len(returns)
    coords = {"day": np.arange(n_days), "step": np.arange(1, n_days)}
    with pm.Model(coords=coords) as model:
        step_size = pm.Exponential("step_size", scale=step_size_mean)
        nu_minus_two = pm.Exponential("nu_minus_two", scale=10)
        nu = pm.Deterministic("nu", 2 + nu_minus_two)

        h0 = pm.Normal("h0", mu=np.log(0.01), sigma=1)
        z = pm.Normal("z", mu=0, sigma=1, dims="step")
        walk = h0 + pt.cumsum(step_size * z)
        h = pm.Deterministic("h", pt.concatenate([h0[None], walk]), dims="day")

        pm.StudentT("returns", nu=nu, mu=0, sigma=pm.math.exp(h),
                    observed=returns, dims="day")
    return model
