import numpy as np

from src.simulate import simulate_returns


def test_output_lengths() -> None:
    returns, h = simulate_returns(n_days=100)
    assert returns.shape == (100,)
    assert h.shape == (100,)


def test_first_h_is_log_initial_scale() -> None:
    _, h = simulate_returns(initial_scale=0.02)
    assert h[0] == np.log(0.02)


def test_same_seed_gives_same_data() -> None:
    returns_a, h_a = simulate_returns(seed=1)
    returns_b, h_b = simulate_returns(seed=1)
    np.testing.assert_array_equal(returns_a, returns_b)
    np.testing.assert_array_equal(h_a, h_b)


def test_different_seeds_give_different_data() -> None:
    returns_a, h_a = simulate_returns(seed=1)
    returns_b, h_b = simulate_returns(seed=2)
    assert not np.array_equal(returns_a, returns_b)
    assert not np.array_equal(h_a, h_b)


def test_values_are_finite() -> None:
    returns, h = simulate_returns()
    assert np.all(np.isfinite(returns))
    assert np.all(np.isfinite(h))
