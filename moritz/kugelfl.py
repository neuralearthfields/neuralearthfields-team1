"""Reelle Kugelflächenfunktionen als Ortskodierung, wie in Rußwurm et al. 2024
(Geographic Location Encoding with Spherical Harmonics and Sinusoidal Representation Networks, ICLR 2024;
github.com/MarcCoru/locationencoder, pe/spherical_harmonics.py).

Gleiche Merkmale und gleiche Reihenfolge wie dort: für l = 0 … L−1, m = −l … l
  phi = rad(lon + 180), theta = rad(lat + 90)
  m = 0: K(l,0) P_l^0(cos theta)
  m > 0: √2 K(l,m) cos(m phi) P_l^m(cos theta)
  m < 0: √2 K(l,|m|) sin(|m| phi) P_l^|m|(cos theta)
mit Condon-Shortley-Phase, also L² Merkmale.

Anders als dort: die normierten Legendre-Funktionen K·P kommen aus der stabilen Rekursion
(kein Fakultäten-Quotient), deshalb auch für L > 50 und in float32 brauchbar.
xp = numpy, jax.numpy oder torch (für den ONNX-Export).
"""
import math


def sh_merkmale(lon, lat, L, xp):
    grad = math.pi / 180.0  # statt xp.deg2rad: das kann torch nicht nach ONNX exportieren
    phi = (lon + 180.0) * grad
    theta = (lat + 90.0) * grad
    x = xp.cos(theta)
    s = xp.sin(theta)  # theta ∈ [0, π] → s ≥ 0, wie sqrt((1−x)(1+x)) im Original
    Q = {}  # Q[(l, m)] = K(l, m) · P_l^m(x)
    for m in range(L):
        if m == 0:
            qmm = xp.full_like(x, math.sqrt(1.0 / (4.0 * math.pi)))
        else:
            qmm = -math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * s * Q[(m - 1, m - 1)]
        Q[(m, m)] = qmm
        if m + 1 < L:
            Q[(m + 1, m)] = math.sqrt(2.0 * m + 3.0) * x * qmm
        for l in range(m + 2, L):
            a = math.sqrt((4.0 * l * l - 1.0) / (l * l - m * m))
            b = math.sqrt(((l - 1.0) ** 2 - m * m) / (4.0 * (l - 1.0) ** 2 - 1.0))
            Q[(l, m)] = a * (x * Q[(l - 1, m)] - b * Q[(l - 2, m)])
    cos_m = [None] + [xp.cos(m * phi) for m in range(1, L)]
    sin_m = [None] + [xp.sin(m * phi) for m in range(1, L)]
    r2 = math.sqrt(2.0)
    Y = []
    for l in range(L):
        for m in range(-l, l + 1):
            if m == 0:
                Y.append(Q[(l, 0)])
            elif m > 0:
                Y.append(r2 * cos_m[m] * Q[(l, m)])
            else:
                Y.append(r2 * sin_m[-m] * Q[(l, -m)])
    return xp.stack(Y, -1)  # positional: numpy, jax.numpy und torch
