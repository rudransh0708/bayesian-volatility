import arviz as az
import numpy as np
import xarray as xr

from src.fitting import h_coverage, parameter_summary, passes_checks, sampling_diagnostics


def fake_idata(n_divergent: int = 0) -> xr.DataTree:
    """A small fake posterior: 4 chains x 1000 draws of independent normals."""
    rng = np.random.default_rng(0)
    diverging = np.zeros((4, 1000), dtype=bool)
    diverging[0, :n_divergent] = True
    return az.from_dict({
        "posterior": {"step_size": rng.normal(size=(4, 1000)),
                      "nu": rng.normal(size=(4, 1000)),
                      "h": rng.normal(size=(4, 1000, 3))},
        "sample_stats": {"diverging": diverging},
    })


def test_sampling_diagnostics_on_well_mixed_draws() -> None:
    diag = sampling_diagnostics(fake_idata(n_divergent=2))
    assert diag["divergences"] == 2
    assert diag["max_rhat"] < 1.01
    assert diag["min_ess_bulk"] > 400
    assert not passes_checks(diag)


def test_passes_checks_thresholds() -> None:
    good = {"divergences": 0, "max_rhat": 1.005, "min_ess_bulk": 500, "min_ess_tail": 500}
    assert passes_checks(good)
    assert not passes_checks(good | {"max_rhat": 1.02})
    assert not passes_checks(good | {"min_ess_tail": 300})


def test_parameter_summary_of_standard_normal() -> None:
    median, low, high = parameter_summary(fake_idata(), "step_size")
    assert abs(median) < 0.1
    assert abs(low + 1.645) < 0.1 and abs(high - 1.645) < 0.1


def test_h_coverage_counts_values_inside_interval() -> None:
    assert h_coverage(fake_idata(), np.array([0.0, 0.5, 5.0])) == 2 / 3
