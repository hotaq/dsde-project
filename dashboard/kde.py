"""Weighted 2-D Gaussian kernel density estimate on a lat/lon grid (numpy only, no scipy)."""
import numpy as np

KM_PER_DEG_LAT = 110.57


def kde(lat, lon, weights, bandwidth_km: float, n: int = 220, pad_km: float = 3.0):
    """Density (per km², integrates to 1) on an n×n grid; row 0 is the north edge.

    Returns (density, bounds) with bounds = [west, south, east, north] in degrees.
    Points are projected to km (equirectangular, fine at city scale) so the kernel is round on the ground.
    """
    lat, lon, w = (np.asarray(a, float) for a in (lat, lon, weights))
    kx = 111.32 * np.cos(np.radians(lat.mean()))
    x, y = lon * kx, lat * KM_PER_DEG_LAT
    gx = np.linspace(x.min() - pad_km, x.max() + pad_km, n)
    gy = np.linspace(y.max() + pad_km, y.min() - pad_km, n)  # north → south, image row order
    ex = np.exp(-0.5 * ((gx[:, None] - x) / bandwidth_km) ** 2)  # (n, points)
    ey = np.exp(-0.5 * ((gy[:, None] - y) / bandwidth_km) ** 2)
    dens = (ey * (w / w.sum())) @ ex.T / (2 * np.pi * bandwidth_km**2)  # Gaussian kernel is separable
    return dens, [gx[0] / kx, gy[-1] / KM_PER_DEG_LAT, gx[-1] / kx, gy[0] / KM_PER_DEG_LAT]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    lat, lon = 13.75 + rng.normal(0, 0.03, 50), 100.5 + rng.normal(0, 0.03, 50)
    d, (w, s, e, nn) = kde(lat, lon, rng.uniform(0.5, 2, 50), 1.0, n=300, pad_km=8)
    cell_km2 = ((e - w) * 111.32 * np.cos(np.radians(lat.mean())) / 299) * ((nn - s) * KM_PER_DEG_LAT / 299)
    assert abs(d.sum() * cell_km2 - 1) < 0.02, d.sum() * cell_km2  # a density integrates to 1
    one, _ = kde([13.75], [100.5], [1], 1.0, n=101, pad_km=5)
    assert one.argmax() == 50 * 101 + 50  # single point → peak at the grid centre
    print("ok")
