# Pólya–Gamma sampling for correlated Poisson counts

Reproduction code for the synthetic experiment and the southern Italy earthquake
analysis in the uniform-ergodicity manuscript by Cristina Chavez Chong,
Matthias Holschneider, and Manfred Opper. The scripts produce figures, posterior
summaries, posterior predictive checks, and multi-chain convergence diagnostics.

## Run the experiments

Use Python 3.12 and SuiteSparse with CHOLMOD. The tested environment used
Python 3.12.13 and SuiteSparse 7.13.0 on macOS ARM64. On macOS, install SuiteSparse
with `brew install suite-sparse`. For other platforms, see the
[scikit-sparse installation instructions](https://scikit-sparse.readthedocs.io/en/latest/overview.html).

From the archive root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MPLBACKEND=Agg python -m experiments.exp_uniform_ergodicity_local_lambda
MPLBACKEND=Agg python -m experiments.exp_south_italy_local_lambda
```

| Experiment | Results |
| --- | --- |
| Synthetic, three chains with 8,000 retained draws each | `outputs/synthetic/` contains the true and posterior mean fields figure, MCMC diagnostics CSV, and an NPZ with the generated data and posterior summaries. |
| Southern Italy, three chains with 9,000 retained draws each | `outputs/southern_italy/` contains the maps, total-intensity figure, posterior predictive figure, and three-chain total-intensity diagnostics CSV. The paper's reference-chain summaries are regenerated in `seed_202/summary.txt` and `seed_202/posterior_summary.npz`. |

## Inputs and comparison with the manuscript

- The synthetic generator uses data seed 20261124 and chain seeds 1, 2, and 3.
  The original synthetic data contain 1,297 observed events and a true total
  intensity of 1248.9.
- The earthquake analysis starts from the original declustered count grid
  included in `data/southern_italy_grid.npz`. See [data provenance](data/README.md).
  The grid contains 3,211 events in 13,113 cells. It has 11,441 empty cells,
  24 cells with at least 10 events, and a maximum count of 71.
- The manuscript uses a Gaussian prior mean of approximately −4.37 and an
  operator scale of 10 grid units (50 km / 5 km) for the earthquake analysis.
- Fresh runs preserve the historical saddlepoint Pólya–Gamma sampling method
  and seed its random generator. The historical implementation left that
  generator unseeded, so fresh Monte Carlo output can differ. The theoretical
  result is for the Gibbs kernel with exact Pólya–Gamma updates.

## Recreate the reported results from saved outputs

```sh
MPLBACKEND=Agg python -m experiments.replay_reference
```

This regenerates the manuscript figures, diagnostics, and predictive summaries
under `outputs/reference/` using the saved summaries and traces in
`reference/`. The reference earthquake run gives a posterior mean of 3214.841,
median of 3214.467, and 95% credible interval of [3107.858, 3325.036].
The synthetic total-intensity bulk ESS rounds to 11,443, and the earthquake
total-intensity bulk ESS rounds to 2,770.

The sampler and experiment scripts were taken from bvaluepg commit
`f0f93ae` and adapted for a
standalone run. The code license is in [LICENSE](LICENSE).
