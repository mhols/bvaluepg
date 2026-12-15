"""Small-grid checks for the experiment used in the live demo."""

from pathlib import Path
import runpy

import numpy as np
import pytest

script = Path(__file__).resolve().parents[1] / "experiments" / "spatial-esperiment.py"
SpatialExperiment = runpy.run_path(str(script))["SpatialExperiment"]


@pytest.mark.parametrize("stencil", ["5pt", "9pt"])
@pytest.mark.parametrize("boundary", ["zero", "symmetric"])
def test_kernel_and_prior_draw(stencil, boundary):
    shape = (4, 5)
    exp = SpatialExperiment(np.zeros(shape), stencil=stencil, boundary=boundary,
                            rho=2, v2=4, mu=-1.5, lam=8)
    covariance = np.linalg.inv(exp.Q.toarray())
    for row, col in [(0, 1), (2, 2)]:
        reference = covariance[:, row * shape[1] + col].reshape(shape)
        np.testing.assert_allclose(exp.covariance_kernel(row, col), reference)

    # Reconstruct the sampling transform from a full-rank set of seeded noises.
    seeds = range(np.prod(shape))
    noise = np.column_stack([np.random.default_rng(s).normal(size=np.prod(shape)) for s in seeds])
    fields = np.column_stack([(exp.draw_prior(s) - exp.mu).ravel() for s in seeds])
    transform = np.linalg.solve(noise.T, fields.T).T
    np.testing.assert_allclose(transform @ transform.T, covariance)


def test_run_pg_averages_rates(monkeypatch):
    counts = np.arange(12).reshape(3, 4) % 4
    exp = SpatialExperiment(counts, stencil="5pt", boundary="symmetric",
                            rho=2, v2=1.5, mu=-2, lam=8)
    sample_posterior = exp.estimator.sample_posterior
    rates = []

    def record_draws(model, **kwargs):
        for f in sample_posterior(model, **kwargs):
            rates.append(model.field_from_f(f))
            yield f

    monkeypatch.setattr(exp.estimator, "sample_posterior", record_draws)
    actual = exp.run_pg(n_iter=8, burn_in=2, start_offset=-1)
    assert len(rates) == 6
    np.testing.assert_allclose(actual, np.mean(rates, axis=0).reshape(counts.shape))
