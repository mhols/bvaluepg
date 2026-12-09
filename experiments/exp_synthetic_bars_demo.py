"""Kurzer Live-Lauf für das synthetische Balkenexperiment."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polyagammapoisson.covariance_kernels import precision_matern
from polyagammapoisson.polyagammadensity import PolyaGammaDensity2D

RHO, V2, MU, LAM = 6.0, 4.0, -3.7, 12.0
N_ITER, BURN_IN = 200, 50

with np.load(ROOT / "data/synthetic/bars_synthetic_catalog_truth.npz") as data:
    truth = data["lambda_true"]
    counts = data["counts"]

ny, nx = counts.shape
prior_mean = np.full(counts.size, MU)
precision = precision_matern(n=ny, m=nx, rho=RHO, v2=V2, boundary="symmetric")
sampler = PolyaGammaDensity2D(n=ny, m=nx, lam=LAM)
sampler.set_prior_Gaussian(prior_mean=prior_mean, prior_precision=precision, sparse=True)
sampler.set_nobs(counts.ravel())

print(f"PG-Kurzlauf: {N_ITER} Iterationen, davon {BURN_IN} Einlaufphase", flush=True)
draws = sampler.sample_posterior(
    n_iter=N_ITER, burn_in=BURN_IN, initial_f=prior_mean - 2,
    sample_lam=False, sparse_method="a",
)
mean = np.mean([sampler.field_from_f(field) for field in draws], axis=0).reshape(ny, nx)
print(f"Mittlerer Balken: {mean[32, 14:50].mean():.2f} erwartete Ereignisse/Zelle")

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharex=True, sharey=True,
                         layout="constrained")
panels = [
    (truth, "Vorgegebene Zellmittel", truth.max(), "Erwartete Ereignisse/Zelle"),
    (counts, "Beobachtete Counts", counts.max(), "Ereignisse/Zelle"),
    (mean, "Posteriores Mittel (Kurzlauf)", truth.max(), "Erwartete Ereignisse/Zelle"),
]
for ax, (values, title, maximum, unit) in zip(axes, panels):
    image = ax.imshow(values, origin="lower", vmin=0, vmax=maximum)
    ax.set(title=title, xlabel="Spalte")
    fig.colorbar(image, ax=ax, shrink=0.7, label=unit)
axes[0].set_ylabel("Zeile")
plt.show()
