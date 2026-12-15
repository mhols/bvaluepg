"""Theoretisches Semivariogramm des latenten 5-Punkt-Gauss-Priors.

Profil vom Zentrum nach rechts; konstanter Priormittelwert wie im Referenzfall.
Fuer C = P^-1 gilt gamma(c,j) = (C_cc + C_jj - 2*C_cj) / 2.

--> Ich  rechnen gleichwertig mit d = e_c - e_j: gamma(c,j) = d.T @ solve(P,d) / 2.

Das gilt auch bei unterschiedlichen Randvarianzen. Es ist kein Count-Variogramm
und kein Fit von rho an Daten. Die Linie v2 ist nur eine Referenz, kein allgemein
gueltiges Plateau auf dem endlichen Gitter.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import factorized

# Lokales Paket auch beim direkten Skriptstart aus einem anderen Ordner finden.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from polyagammapoisson import covariance_kernels as ck


# Parameter hier aendern. rho und Abstaende sind in Gittereinheiten.
NY, NX = 41, 41
RHO = 4.0
V2 = 1.0
BOUNDARIES = ("zero", "symmetric")

cy, cx = NY // 2, NX // 2
center = cy * NX + cx  # C-order: Zeile * Anzahl Spalten + Spalte
distances = np.arange(NX - cx)

fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)

for boundary in BOUNDARIES:
    precision = ck.precision_matern(
        n=NY, m=NX, rho=RHO, v2=V2, boundary=boundary,
    )
    solve = factorized(precision.tocsc())  # Nur einmal pro Randregel faktorisieren.
    semivariogram = np.zeros(len(distances))

    for step in distances:
        target = cy * NX + cx + step
        difference = np.zeros(NY * NX)
        difference[center] = 1.0
        difference[target] -= 1.0
        semivariogram[step] = 0.5 * difference @ solve(difference)

    ax.plot(distances, semivariogram, "o-", markersize=3, label=boundary)
    print(f"{boundary}: gamma(0)={semivariogram[0]:.6g}, "
          f"gamma(Rand)={semivariogram[-1]:.6g}")

ax.axhline(V2, color="grey", linestyle="--", label="Zentrale Varianz v2 (Referenz)")
ax.set(
    title=f"Prior-Semivariogramm: horizontal ab Zentrum, rho={RHO:g}",
    xlabel="Abstand vom Zentrum [Gitterzellen]",
    ylabel=r"$\gamma(c,j)=\frac{1}{2}\,\mathrm{Var}(f_c-f_j)$",
)
ax.grid(alpha=0.25)
ax.legend()
plt.show()
