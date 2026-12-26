"""Plot simulated returns and the true scale exp(h).

Run from the project root:  python3 -m scripts.plot_simulation
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.plotting import BASELINE_COLOR, BLUE, INK, SECONDARY_INK, save_figure, style_axis
from src.simulate import simulate_returns

OUTPUT_PATH = Path("figures/simulated_returns.png")


def plot_simulation(returns: np.ndarray, h: np.ndarray, path: Path) -> None:
    """Save a two-panel plot: daily returns above, true scale exp(h) below."""
    days = np.arange(len(returns))
    fig, (ax_r, ax_s) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax_r.plot(days, returns * 100, color=BLUE, linewidth=1)
    ax_r.axhline(0, color=BASELINE_COLOR, linewidth=0.8)
    style_axis(ax_r, "Daily return (%)")
    ax_r.set_title("Simulated data: returns and the true scale that generated them",
                   color=INK, loc="left")

    ax_s.plot(days, np.exp(h) * 100, color=BLUE, linewidth=2)
    style_axis(ax_s, "True scale exp(h) (%)")
    ax_s.set_xlabel("Day", color=SECONDARY_INK)
    save_figure(fig, path)


def main() -> None:
    returns, h = simulate_returns()
    plot_simulation(returns, h, OUTPUT_PATH)
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
