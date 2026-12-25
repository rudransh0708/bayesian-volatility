"""Simulate fake daily returns from a stochastic volatility model."""

import numpy as np


def simulate_returns(
    n_days: int = 500,
    step_size: float = 0.05,
    nu: float = 8,
    initial_scale: float = 0.01,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate returns whose scale follows a Gaussian random walk in log space.

    The model is::

        h[0] = log(initial_scale)
        h[t] = h[t-1] + Normal(0, step_size)          for t = 1, ..., n_days - 1
        r[t] ~ StudentT(nu, mu=0, sigma=exp(h[t]))    for t = 0, ..., n_days - 1

    Parameters
    ----------
    n_days : int
        Number of days to simulate.
    step_size : float
        Standard deviation of the daily change in ``h``.
    nu : float
        Degrees of freedom of the Student-t. Smaller values give fatter tails.
    initial_scale : float
        Scale of returns on day 0, so ``h[0] = log(initial_scale)``.
    seed : int or None
        Seed for ``np.random.default_rng``. The same seed gives the same data.

    Returns
    -------
    returns : np.ndarray
        Simulated daily returns, shape ``(n_days,)``.
    h : np.ndarray
        True log-scale for each day, shape ``(n_days,)``.
    """
    rng = np.random.default_rng(seed)

    steps = rng.normal(loc=0.0, scale=step_size, size=n_days - 1)
    h = np.empty(n_days)
    h[0] = np.log(initial_scale)
    h[1:] = h[0] + np.cumsum(steps)

    z = rng.standard_t(df=nu, size=n_days)
    returns = np.exp(h) * z
    return returns, h
