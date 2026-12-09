"""Four-chain fixed-scale Bars reference. Run with the repository's .venv/bin/python.

Each run creates a neu directory in results/synthetic_reference_chains.
traces in draws.npz have axes (chain, retained iteration, quantity).
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch

import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polyagammapoisson import covariance_kernels as ck, polyagammadensity as pg

DATA = ROOT / "data/synthetic/bars_synthetic_catalog_truth.npz"
RHO, MU, V2, LAM = 6.0, -3.7, 4.0, 12.0
BOUNDARY = "symmetric"
ITERATIONS, BURN = 3200, 800
START_OFFSETS = (-2., -1., 1., 2.)
SEED = 20261130
BAR_ROWS = (24, 32, 40)
NAMES = ["bar24_mean", "bar32_mean", "bar40_mean", "background_sum",
         "grid_sum", "background_cell_10_10", "bar_cell_32_32"]


def run_chain(index):
    with np.load(DATA) as data:
        counts, truth = data["counts"], data["lambda_true"]
    ny, nx = counts.shape
    precision = ck.precision_matern(n=ny, m=nx, rho=RHO, v2=V2, boundary=BOUNDARY)
    prior_mean = np.full(counts.size, MU)
    model = pg.PolyaGammaDensity2D(n=ny, m=nx, lam=LAM)
    model.set_prior_Gaussian(prior_mean=prior_mean, prior_precision=precision, sparse=True)
    model.set_data(counts.ravel())
    # The sampler seeds NumPy; its native PG backend takes a separate Generator.
    seed, pg_seed = np.random.SeedSequence([SEED, index]).generate_state(2)
    pg_draw = partial(pg.random_polyagamma, random_state=np.random.default_rng(pg_seed))
    draws = model.sample_posterior(n_iter=ITERATIONS, burn_in=BURN, thin=1,
                                   initial_f=prior_mean + START_OFFSETS[index],
                                   random_seed=int(seed), sample_lam=False, sparse_method="a")
    trace = np.empty((ITERATIONS - BURN, len(NAMES)))
    mean = np.zeros(counts.shape)
    m2 = np.zeros_like(mean)
    background = truth == 0.3
    with patch.object(pg, "random_polyagamma", pg_draw), open(os.devnull, "w") as log, redirect_stdout(log):
        for k, field in enumerate(draws, 1):
            rate = LAM * expit(field.reshape(counts.shape))
            delta = rate - mean
            mean += delta / k
            m2 += delta * (rate - mean)
            trace[k-1] = [*rate[list(BAR_ROWS), 14:50].mean(axis=1), rate[background].sum(),
                          rate.sum(), rate[10, 10], rate[32, 32]]
    if k != len(trace) or not np.isfinite(trace).all():
        raise ValueError("Incomplete chain or nonfinite trace")
    np.testing.assert_allclose(36 * trace[:, :3].sum(axis=1) + trace[:, 3], trace[:, 4])
    return trace, mean, m2


# Rank-normalized/folded split R-hat and split-chain ESS.
# Reference: https://mc-stan.org/docs/reference-manual/analysis.html
def normal_scores(x):
    return ndtri((rankdata(x).reshape(x.shape) - 0.375) / (x.size + 0.25))


def variance_terms(x):
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    pooled = (1 - 1/n) * within + x.mean(axis=1).var(ddof=1)
    return within, pooled


def rhat(x):
    within, pooled = variance_terms(x)
    return np.sqrt(pooled / within)


def ess(x):
    # Geyer's initial positive and initial monotone sequence of lag pairs.
    n = x.shape[1]
    within, pooled = variance_terms(x)
    centered = x - x.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(centered, n=2*n, axis=1)
    acov = np.fft.irfft(abs(fft)**2, n=2*n, axis=1)[:, :n].mean(axis=0) / n
    rho = 1 - (within - acov) / pooled
    rho[0] = 1
    pairs = rho[:2*(n//2)].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    positive = pairs[:stop[0]] if stop.size else pairs
    tau = -1 + 2*np.minimum.accumulate(positive).sum()
    return x.size / max(tau, 1/np.log10(x.size))


def diagnostics(chains):
    half = chains.shape[1] // 2
    split = np.concatenate((chains[:, :half], chains[:, -half:]))
    z = normal_scores(split)
    folded = normal_scores(abs(split - np.median(split)))
    tail = [ess((split <= q).astype(float)) for q in np.quantile(split, [.05, .95])]
    return dict(mean=chains.mean(), rank_rhat=max(rhat(z), rhat(folded)),
                bulk_ess=ess(z), tail_ess=min(tail),
                mcse_mean=chains.std(ddof=1)/np.sqrt(ess(split)))


if __name__ == "__main__":
    parent = ROOT / "results/synthetic_reference_chains"
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=f"rho_{RHO:g}_", dir=parent))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_chain, range(len(START_OFFSETS))))
    traces, means, m2 = map(np.stack, zip(*results))
    n = traces.shape[1]
    mean = means.mean(axis=0)
    sd = np.sqrt((m2.sum(axis=0) + n*((means-mean)**2).sum(axis=0)) / (len(means)*n-1))
    np.savez_compressed(out / "draws.npz", traces=traces, trace_names=NAMES,
                        chain_means=means, rate_mean=mean, rate_sd=sd)
    config = dict(rho=RHO, mu=MU, v2=V2, lam=LAM, boundary=BOUNDARY, sparse_method="a",
                  seed=SEED, start_offsets=START_OFFSETS, iterations=ITERATIONS, burn=BURN,
                  pg_method="saddle", input=str(DATA.relative_to(ROOT)),
                  input_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  code_head=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(),
                  experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = [dict(quantity=name, **diagnostics(traces[:,:,j])) for j, name in enumerate(NAMES)]
    with (out / "diagnostics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out)
    print((out / "diagnostics.csv").read_text())
