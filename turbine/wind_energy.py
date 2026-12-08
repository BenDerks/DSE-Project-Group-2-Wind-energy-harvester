import numpy as np
 
BETZ = 16 / 27
 
 
def bin_probability(v, A, k, width=1.0):
    """Probability of each wind-speed bin (centre v, given width) for Weibull(A, k).
    v: (n_v,), A and k: (n_loc, 1) or scalars. Returns (n_loc, n_v)."""
    v, A, k = np.asarray(v, float), np.asarray(A, float), np.asarray(k, float)
    if np.any(A <= 0) or np.any(k <= 0):
        raise ValueError("Weibull A and k must be positive")
    if np.any(v < 0):
        raise ValueError("wind speed must be non-negative")
    lo = np.maximum(v - width / 2, 0.0)
    hi = v + width / 2
    return np.exp(-(lo / A) ** k) - np.exp(-(hi / A) ** k)
 
 
def power_density_bins(v, rho, cp, cut_in, cut_out):
    """Power per rotor area [W/m^2] per speed bin; zero outside (cut_in, cut_out)."""
    v, rho = np.asarray(v, float), np.asarray(rho, float)
    if not 0 <= cp <= BETZ:
        raise ValueError(f"cp must be in [0, Betz={BETZ:.4f}], got {cp}")
    if cut_in >= cut_out:
        raise ValueError("cut_in must be smaller than cut_out")
    if np.any(rho <= 0):
        raise ValueError("air density must be positive")
    if np.any(v < 0):
        raise ValueError("wind speed must be non-negative")
    return 0.5 * rho * v ** 3 * cp * ((v > cut_in) & (v < cut_out))
 
 
def downtime_hours(p, v, cut_in, cut_out, hours=8760):
    """Hours per year outside the operating range (complement of power_density_bins)."""
    v = np.asarray(v, float)
    operating = (v > cut_in) & (v < cut_out)
    return hours * np.sum(np.asarray(p) * ~operating, axis=-1)