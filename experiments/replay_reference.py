"""Regenerate manuscript summaries and figures from the saved runs."""

import arviz as az
import numpy as np

from . import exp_south_italy_local_lambda as italy
from . import exp_uniform_ergodicity_local_lambda as synthetic


ROOT = synthetic.REPO_ROOT
REFERENCE = ROOT / "reference"
OUTPUT = ROOT / "outputs" / "reference"


def save_diagnostics(traces, directory):
    idata = az.from_dict({"posterior": traces})
    diagnostics = az.summary(idata, kind="diagnostics", round_to="none")
    diagnostics.to_csv(directory / "mcmc_convergence_diagnostics.csv")


def replay_synthetic(directory):
    directory.mkdir(parents=True, exist_ok=True)
    synthetic.PLOTS_DIR = directory
    with np.load(REFERENCE / "synthetic.npz") as data:
        burn_in = int(data["summary_burn_in"])
        traces = {
            label: np.stack([data[f"{chain}_{field}"][burn_in:] for chain in synthetic.INITIAL_MEANS])
            for label, field in (
                ("mean_f", "mean_f_trace"),
                ("mean_lambda", "mean_lambda_trace"),
                ("total_intensity", "total_rate_trace"),
            )
        }
        chains = {
            chain: {"posterior_f_mean": data[f"{chain}_posterior_f_mean"]}
            for chain in synthetic.INITIAL_MEANS
        }
        synthetic.draw_fields(chains, data["true_f"], data["true_rate"], data["counts"])
    save_diagnostics(traces, directory)


def replay_italy(directory):
    directory.mkdir(parents=True, exist_ok=True)
    italy.OUTPUT_DIR = directory
    grid = italy.load_grid()
    counts = grid["counts"]
    observed = {
        "total": int(counts.sum()),
        "zero_cells": int(np.count_nonzero(counts == 0)),
        "cells_ge_10": int(np.count_nonzero(counts >= 10)),
        "maximum": int(counts.max()),
    }
    with np.load(REFERENCE / "southern_italy.npz") as data:
        np.testing.assert_array_equal(counts, data["counts"])
        trace = data["total_rate_trace"]
        traces = np.stack([trace, data["trace_303"], data["trace_404"]])
        posterior = {
            key: data[key] for key in ("f_mean", "f_sd", "lam_mean", "lam_sd", "rate_mean",
                                      "rate_sd", "f_lam_corr", "total_rate_trace")
        }
        posterior.update(
            observed_stats=observed,
            predictive_stats={key: data[f"ppc_{key}"] for key in observed},
            n_kept=trace.size,
            posterior_rate_samples=[],
        )
        italy.make_figures(grid, posterior)
        italy.save_results(directory, counts, data["initial_f_fixed_lambda_map"], posterior)
    save_diagnostics({"total_intensity": traces}, directory)


if __name__ == "__main__":
    replay_synthetic(OUTPUT / "synthetic")
    replay_italy(OUTPUT / "southern_italy")
    print(f"Reference figures and summaries: {OUTPUT}")
