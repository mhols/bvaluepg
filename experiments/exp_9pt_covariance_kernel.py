"""Kovarianz einer ausgewählten Zelle mit dem gesamten 9-Punkt-Priorfeld."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import factorized

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polyagammapoisson.covariance_kernels import precision_matern_9pt

NY, NX = 41, 41
RHO, V2 = 4.0, 1.0
CELLS = {"Zentrum": (NY // 2, NX // 2), "Randnah": (NY // 2, NX - 3)}
BOUNDARIES = ("zero", "symmetric")
OUTPUT = ROOT / "plots"


def covariance_column(solve, shape, cell):
    """Loese P k = e_c und bringe die Kovarianzspalte zurueck aufs Gitter."""
    impulse = np.zeros(shape)
    impulse[cell] = 1.0
    return solve(impulse.ravel()).reshape(shape)


def main():
    kernels = {}
    for boundary in BOUNDARIES:
        precision = precision_matern_9pt(n=NY, m=NX, rho=RHO, v2=V2, boundary=boundary)
        solve = factorized(precision.tocsc())
        for label, cell in CELLS.items():
            kernels[label, boundary] = covariance_column(solve, (NY, NX), cell)

    subtitle = rf"{NY} × {NX} Zellen · $\rho={RHO:g}$ · zentrale Varianz $v^2={V2:g}$"
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8), layout="constrained",
                             sharex=True, sharey=True)
    fig.suptitle("Kovarianzkern des 9-Punkt-Priors\n" + subtitle)
    vmin = min(0, min(kernel.min() for kernel in kernels.values()))
    vmax = max(kernel.max() for kernel in kernels.values())
    for i, (label, (row, col)) in enumerate(CELLS.items()):
        for j, boundary in enumerate(BOUNDARIES):
            ax = axes[i, j]
            kernel = kernels[label, boundary]
            im = ax.imshow(kernel, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            ax.scatter(col, row, s=90, facecolors="none", edgecolors="white", linewidths=1.5)
            ax.set_title(f"{label} ({row}, {col}) · {boundary}")
            ax.text(0.03, 0.03, f"Varianz der markierten Zelle: {kernel[row, col]:.2f}",
                    transform=ax.transAxes, color="white", fontsize=9)
    fig.supxlabel("Spalte")
    fig.supylabel("Zeile")
    fig.colorbar(im, ax=axes, shrink=0.82, label=r"$\operatorname{Cov}(f_j,f_c)$")

    profiles, panels = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained",
                                    sharex=True, sharey=True)
    profiles.suptitle("Horizontale Schnitte durch die markierten Zellen\n" + subtitle)
    for ax, (label, (row, col)) in zip(panels, CELLS.items()):
        for boundary, color in zip(BOUNDARIES, ("#16697a", "#b35d18")):
            ax.plot(np.arange(NX) - col, kernels[label, boundary][row, :],
                    lw=2, color=color, label=boundary)
        ax.axvline(0, color="0.5", linestyle=":", lw=1)
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    profiles.supxlabel("Spaltenabstand zur Referenzzelle")
    profiles.supylabel(r"$\operatorname{Cov}(f_j,f_c)$")

    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / "prior_9pt_covariance_maps.png", dpi=220)
    profiles.savefig(OUTPUT / "prior_9pt_covariance_profiles.png", dpi=220)
    plt.show()


if __name__ == "__main__":
    main()


# Die Karten zeigen den 9-Punkt-Prior vor Einbezug der Daten. Die Achsen geben
# Spalte und Zeile im Gitter an. Der weiße Ring markiert die Referenzzelle c.
# Die Farbe in Zelle j zeigt Cov(f_j, f_c), also wie stark ihr latenter
# Feldwert gemeinsam mit dem der Referenzzelle schwankt. Alle vier Karten
# verwenden dieselbe Farbskala. Am Ring steht die Priorvarianz Var(f_c).
#
# Die Profile zeigen dieselben Kovarianzen entlang der Zeile durch den Ring.
# Auf der x-Achse steht der Spaltenabstand zur Referenzzelle, auf der y-Achse
# die Kovarianz. Bei Abstand 0 liest man die Varianz der Referenzzelle ab.
# Im Zentrum liegen die Kurven für zero und symmetric fast übereinander.
# Für die randnahe Zelle beträgt die Varianz mit den Standardeinstellungen
# rund 0,61 bei zero und 1,48 bei symmetric.
