"""Interaktive Gitterexperimente mit festem Matérn-Prior und fester Skala."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polyagammapoisson.covariance_kernels import precision_matern, precision_matern_9pt
from polyagammapoisson.polyagammadensity import PolyaGammaDensity2D


class SpatialExperiment:
    """Count-Grid and model parameters for kernel plots and PG runs."""

    def __init__(self, counts, *, stencil, boundary, rho, v2, mu, lam,
                 estimator=PolyaGammaDensity2D):
        counts = np.asarray(counts)
        #fallbacks
        if counts.ndim != 2 or not counts.size:
            raise ValueError("counts muss ein nichtleeres 2D-Gitter sein")
        if not np.all(np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))):
            raise ValueError("counts muss endliche, ganzzahlige Beobachtungen >= 0 enthalten")
        builders = {"5pt": precision_matern, "9pt": precision_matern_9pt}
        if stencil not in builders or boundary not in ("zero", "symmetric"):
            raise ValueError("stencil: 5pt/9pt; boundary: zero/symmetric")
        if not np.isfinite([rho, v2, mu, lam]).all() or min(rho, v2, lam) <= 0:
            raise ValueError("Endliche Parameter und positive Werte für rho, v2, lam erforderlich")
        
        # Parameter für diesen Versuch übernehmen.
        self.counts = counts.astype(int, copy=True)
        self.counts.setflags(write=False)
        self.mu = mu
        self.lam = lam
        self.estimator = estimator
        self.label = f"{stencil} · {boundary} · ρ={rho:g}"
        ny, nx = counts.shape
        # Der Builder gibt A bereits auf die zentrale Varianz v2 skaliert zurück.
        # Für dieses skalierte A gilt Q = A.T @ A.
        self.Q, A = builders[stencil](
            n=ny, m=nx, rho=rho, v2=v2, boundary=boundary, cholesky=True,
        )
        self._factor = splu(A.tocsc())

    def covariance_kernel(self, row, col):
        """Spalte der Prior-Kovarianz Σ = Q⁻¹ für die Referenzzelle (row, col)."""
        # Im PG-Modell liefert central_delta(iy=row, jx=col) dieselbe Spalte als Vektor.
        ny, nx = self.counts.shape
        if not (0 <= row < ny and 0 <= col < nx):
            raise ValueError("Referenzzelle liegt außerhalb des Gitters")
        impulse = np.zeros((ny, nx))
        impulse[row, col] = 1
        rhs = self._factor.solve(impulse.ravel(), trans="T")
        return self._factor.solve(rhs).reshape(ny, nx)

    def draw_prior(self, seed=None):
        """Ziehe z ~ N(0, I) und löse A (f - mu) = z mit dem skalierten A."""
        # Im PG-Modell zieht random_prior_parameters() ebenfalls f, dort als Vektor.
        noise = np.random.default_rng(seed).standard_normal(self.counts.size)
        return self.mu + self._factor.solve(noise).reshape(self.counts.shape)

    def run_pg(self, *, n_iter, burn_in, start_offset=0.0):
        """Neuer Lauf ab mu + start_offset. Liefert das Mittel von λσ(f) je Zelle."""
        if not 0 <= burn_in < n_iter:
            raise ValueError("Erforderlich: 0 <= burn_in < n_iter")
        ny, nx = self.counts.shape
        model = self.estimator(n=ny, m=nx, lam=self.lam)
        mu = np.full(self.counts.size, self.mu, dtype=float)
        model.set_prior_Gaussian(prior_mean=mu, prior_precision=self.Q, sparse=True)
        model.set_nobs(self.counts.ravel())
        draws = model.sample_posterior(
            n_iter=n_iter, burn_in=burn_in, initial_f=mu + start_offset,
            sample_lam=False, sparse_method="a",
        )
        mean = np.zeros(self.counts.size)
        for k, field in enumerate(draws, 1):
            mean += (model.field_from_f(field) - mean) / k
        return mean.reshape(ny, nx)

    def plot_kernel(self, row, col):
        fig, ax = plt.subplots(layout="constrained")
        image = ax.imshow(self.covariance_kernel(row, col), origin="lower")
        ax.scatter(col, row, facecolors="none", edgecolors="white", s=85)
        ax.set(title=f"Prior-Kovarianz zu ({row}, {col}) · {self.label}",
               xlabel="Spalte", ylabel="Zeile")
        fig.colorbar(image, ax=ax, label="Kovarianz im latenten Feld")
        return fig

    def plot_field(self, field):
        fig, ax = plt.subplots(layout="constrained")
        image = ax.imshow(field, origin="lower")
        ax.set(title=f"Priorziehung · {self.label}", xlabel="Spalte", ylabel="Zeile")
        fig.colorbar(image, ax=ax, label="Latentes Feld f")
        return fig

    def plot_reconstruction(self, mean, *, truth=None):
        """Counts und erwartete Zellcounts auf beschrifteten Farbskalen."""
        rate_max = np.max(mean)
        panels = []
        if truth is not None:
            rate_max = max(rate_max, np.max(truth))
            panels.append((truth, "Vorgegebene Zellmittel", rate_max, "Erwartete Ereignisse/Zelle"))
        panels.extend([
            (self.counts, "Beobachtete Counts", self.counts.max(), "Ereignisse/Zelle"),
            (mean, "Posterior Mean", rate_max, "Erwartete Ereignisse/Zelle"),
        ])
        fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4),
                                 sharex=True, sharey=True, layout="constrained")
        for ax, (field, title, maximum, unit) in zip(axes, panels):
            image = ax.imshow(field, origin="lower", vmin=0, vmax=maximum)
            ax.set(title=title, xlabel="Spalte")
            fig.colorbar(image, ax=ax, shrink=0.7, label=unit)
        axes[0].set_ylabel("Zeile")
        fig.suptitle(self.label)
        return fig

    def plot_row_profile(self, mean, *, row, truth=None):
        fig, ax = plt.subplots(layout="constrained")
        if truth is not None:
            ax.plot(truth[row], label="Vorgegebene Zellmittel", linestyle="--")
        ax.plot(mean[row], label="Posterior Mean")
        ax.set(title=f"Zeile {row} · {self.label}", xlabel="Spalte",
               ylabel="Erwartete Ereignisse/Zelle")
        ax.legend()
        return fig


if __name__ == "__main__":
    # Daten
    with np.load(ROOT / "data/synthetic/bars_synthetic_catalog_truth.npz") as data:
        counts = data["counts"]
        truth = data["lambda_true"]
    ny, nx = counts.shape

    # Versuch 1: Balken mit 5-Punkt-Stencil und symmetrischer Randbedingung.
    bars = SpatialExperiment(
        counts, stencil="5pt", boundary="symmetric",
        rho=6.0, v2=4.0, mu=-3.7, lam=12.0,
    )
    bars.plot_kernel(row=ny // 2, col=nx // 2)
    bars.plot_kernel(row=1, col=nx // 2)
    bars.plot_field(bars.draw_prior(seed=42))
    mean = bars.run_pg(n_iter=200, burn_in=50, start_offset=-2)
    bars.plot_reconstruction(mean, truth=truth)
    bars.plot_row_profile(mean, row=32, truth=truth)

    # Versuch 2: Nullrand
    # bars_zero = SpatialExperiment(
    #     counts, stencil="5pt", boundary="zero",
    #     rho=6.0, v2=4.0, mu=-3.7, lam=12.0,
    # )
    # bars_zero.plot_kernel(row=1, col=nx // 2)
    # mean_zero = bars_zero.run_pg(n_iter=200, burn_in=50, start_offset=-2)
    # bars_zero.plot_row_profile(mean_zero, row=32, truth=truth)

    # Versuch 3: 9-Punkt-Kern und Priorziehung ohne PG-Lauf
    # nine_point = SpatialExperiment(
    #     counts, stencil="9pt", boundary="symmetric",
    #     rho=6.0, v2=4.0, mu=-3.7, lam=12.0,
    # )
    # nine_point.plot_kernel(row=1, col=nx // 2)
    # nine_point.plot_field(nine_point.draw_prior(seed=7))

    # # Idee: 5pt und 9 pt sehen sich doch sehr aehnlich.
    # # Differenzkarte
    # row, col = 1, nx // 2
    # settings = dict(boundary="symmetric", rho=6.0, v2=4.0, mu=-3.7, lam=12.0)
    # five = SpatialExperiment(counts, stencil="5pt", **settings)
    # nine = SpatialExperiment(counts, stencil="9pt", **settings)
    # kernel_5pt = five.covariance_kernel(row, col)
    # kernel_9pt = nine.covariance_kernel(row, col)
    # difference = kernel_9pt - kernel_5pt

    # fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True,
    #                          layout="constrained")
    # fig.suptitle(f"Prior-Kovarianz zu ({row}, {col}) · {settings['boundary']} · ρ={settings['rho']:g}")
    # vmin = min(kernel_5pt.min(), kernel_9pt.min())
    # vmax = max(kernel_5pt.max(), kernel_9pt.max())
    # for ax, kernel, title in zip(axes[:2], (kernel_5pt, kernel_9pt), ("5-Punkt", "9-Punkt")):
    #     image = ax.imshow(kernel, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
    #     ax.set_title(title)
    # fig.colorbar(image, ax=axes[:2], shrink=0.8, label="Kovarianz")

    # # Rot: Die Kovarianz ist beim 9-Punkt-Stencil größer. Blau: Sie ist kleiner.
    # limit = np.abs(difference).max()
    # delta_image = axes[2].imshow(difference, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    # axes[2].set_title("Differenz (9-Punkt − 5-Punkt)")
    # fig.colorbar(delta_image, ax=axes[2], shrink=0.8, label="Kovarianzdifferenz")
    # for ax in axes:
    #     ax.scatter(col, row, facecolors="none", edgecolors="black", s=65)
    #     ax.set_xlabel("Spalte")
    # axes[0].set_ylabel("Zeile")


    plt.show()
