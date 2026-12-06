"""Conversions and small analyses for UV-Vis-NIR spectra: pure numpy/scipy, used by the app and the tests.

- wavelength units (nm, µm, eV, cm⁻¹) and the ordinate kinds T (transmittance), A (absorbance),
  R (reflectance) and F(R) (Kubelka–Munk);
- Savitzky–Golay smoothing, normalisation, peak (maximum / minimum) detection;
- Tauc plots, (αhν)^(1/n) against hν, with a linear fit extrapolated to the band gap;
- luminous and solar averages (T_lum with the CIE 1931 photopic ȳ(λ); T_sol / T_nir / T_vis / T_uv with
  the ASTM G173-03 AM1.5 global-tilt spectrum), as used for thermochromic and NIR-shielding films
  and for the NIR solar reflectance of pigments.

Nothing here changes the stored data of a spectrum; every function returns new arrays.
Values that a conversion cannot give (absorbance of T ≤ 0, F(R) of R ≤ 0 or R > 1, R of F(R) < 0)
come back as NaN, never as a stand-in number; the app draws them as gaps and reports them.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import numpy as np


EV_NM = 1239.841984                      # h c / e in eV nm
DATA_DIR = Path(__file__).resolve().parent / "data"
X_UNITS = ("nm", "um", "eV", "cm-1")
# Axis titles in the graph app's markup (<i>…</i>, _{…}, ^{…}).
X_UNIT_LABELS = {"nm": "Wavelength (nm)", "um": "Wavelength (µm)", "eV": "Photon energy (eV)",
                 "cm-1": "Wavenumber (cm^{-1})"}
X_UNIT_TEXT = {"nm": "nm", "um": "µm", "eV": "eV", "cm-1": "cm⁻¹"}
Y_MODES = ("as_measured", "T", "A", "R", "KM", "tauc")
Y_MODE_LABELS = {"T": "Transmittance (%)", "A": "Absorbance", "R": "Reflectance (%)",
                 "KM": "Kubelka–Munk function, <i>F</i>(<i>R</i>)", "as_measured": "Intensity (a.u.)"}
# Tauc exponents: (αhν)^(1/n) with n = 1/2 (direct allowed), 2 (indirect allowed), 3/2 (direct forbidden), 3 (indirect forbidden).
TAUC_EXPONENTS = {"direct": 2.0, "indirect": 0.5, "direct_forbidden": 2.0 / 3.0, "indirect_forbidden": 1.0 / 3.0}
TAUC_LABELS = {"direct": "(<i>αhν</i>)^{2} (a.u.)", "indirect": "(<i>αhν</i>)^{1/2} (a.u.)",
               "direct_forbidden": "(<i>αhν</i>)^{2/3} (a.u.)", "indirect_forbidden": "(<i>αhν</i>)^{1/3} (a.u.)"}
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")      # NumPy 2 renamed trapz


# ------------------------------------------------------------------------------------------- units
def x_from_nm(x_nm, unit: str) -> np.ndarray:
    """Wavelengths in nm expressed in another axis unit (energy and wavenumber reverse the order of the points)."""
    x = np.asarray(x_nm, dtype=float)
    if unit == "nm":
        return x.copy()
    if unit == "um":
        return x / 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        if unit == "eV":
            return EV_NM / x
        if unit == "cm-1":
            return 1e7 / x
    raise ValueError(f"Unknown axis unit '{unit}'.")


def x_to_nm(x, unit: str) -> np.ndarray:
    """The inverse of x_from_nm (the conversions are their own inverses for eV and cm⁻¹)."""
    x = np.asarray(x, dtype=float)
    if unit == "nm":
        return x.copy()
    if unit == "um":
        return x * 1000.0
    return x_from_nm(x, unit)


def range_in_unit(x_min_nm: float, x_max_nm: float, unit: str) -> tuple[float, float]:
    """A nm range as the axis limits in another unit, low to high."""
    a, b = (float(v) for v in x_from_nm([x_min_nm, x_max_nm], unit))
    return (min(a, b), max(a, b))


# ------------------------------------------------------------------------------------------- ordinates
# "LR" is log10(1/R): reflectance written as an apparent absorbance (integrating-sphere exports labelled "Abs").
# It is a reflectance quantity: R = 10^(−y). It is never guessed; the person chooses it for a spectrum.
REFLECTANCE_MODES = ("R", "KM", "LR")


def _check_mode(mode: str):
    if mode not in ("T", "A", "R", "KM", "LR"):
        raise ValueError(f"Unknown ordinate kind '{mode}'.")


def invalid_for_conversion(y, from_mode: str, from_percent: bool, to_mode: str) -> np.ndarray:
    """Points whose converted value does not exist: T ≤ 0 → A; R ≤ 0 or R > 1 → F(R); F(R) < 0 → R;
    log(1/R) < 0 (R > 1) → F(R)."""
    y = np.asarray(y, dtype=float)
    bad = ~np.isfinite(y)
    if from_mode == "T" and to_mode == "A":
        bad |= y <= 0
    elif from_mode == "R" and to_mode == "KM":
        r = y / 100.0 if from_percent else y
        bad |= (r <= 0) | (r > 1)
    elif from_mode == "KM" and to_mode == "R":
        bad |= y < 0
    elif from_mode == "LR" and to_mode == "KM":
        bad |= y < 0
    elif from_mode == "A" and to_mode == "KM" or from_mode == "KM" and to_mode == "A":
        bad[:] = True
    return bad


def transmittance_fraction(y, mode: str, percent: bool) -> np.ndarray:
    """T as a fraction (0–1) from T or A values."""
    y = np.asarray(y, dtype=float)
    if mode == "T":
        return y / 100.0 if percent else y.copy()
    if mode == "A":
        return np.power(10.0, -y)
    raise ValueError("Transmittance can be derived from transmittance or absorbance only.")


def reflectance_fraction(y, mode: str, percent: bool) -> np.ndarray:
    """R as a fraction (0–1) from R, F(R) or log10(1/R) values."""
    y = np.asarray(y, dtype=float)
    if mode == "R":
        return y / 100.0 if percent else y.copy()
    if mode == "LR":
        return np.power(10.0, -y)
    if mode == "KM":
        f = np.where(y >= 0, y, np.nan)                   # F(R) < 0 has no reflectance
        with np.errstate(invalid="ignore"):
            # 1 + f − √(f² + 2f), written without the cancellation that loses it for large f
            return 1.0 / (1.0 + f + np.sqrt(f * f + 2.0 * f))
    raise ValueError("Reflectance can be derived from reflectance, log10(1/R) or the Kubelka–Munk function only.")


def convert_y(y, from_mode: str, from_percent: bool, to_mode: str, to_percent: bool = False) -> np.ndarray:
    """Convert between T ↔ A and R ↔ F(R) (and from log10(1/R) to R or F(R)). T/A and R/F(R) are different
    quantities: converting across is an error."""
    _check_mode(from_mode)
    _check_mode(to_mode)
    if to_mode == "LR":
        raise ValueError("log10(1/R) is an input kind only.")
    y = np.asarray(y, dtype=float)
    if from_mode in ("T", "A"):
        if to_mode not in ("T", "A"):
            raise ValueError("Transmittance / absorbance cannot be converted to reflectance.")
        t = transmittance_fraction(y, from_mode, from_percent)
        if to_mode == "T":
            return t * 100.0 if to_percent else t
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(t > 0, -np.log10(np.where(t > 0, t, 1.0)), np.nan)
    if to_mode not in ("R", "KM"):
        raise ValueError("Reflectance / Kubelka–Munk cannot be converted to transmittance.")
    r = reflectance_fraction(y, from_mode, from_percent)
    if to_mode == "R":
        return r * 100.0 if to_percent else r
    valid = (r > 0) & (r <= 1)
    safe = np.where(valid, r, 1.0)
    return np.where(valid, (1.0 - safe) ** 2 / (2.0 * safe), np.nan)


def kubelka_munk(r, percent: bool = True) -> np.ndarray:
    """F(R) = (1 − R)² / 2R from the reflectance (percent by default)."""
    return convert_y(r, "R", percent, "KM")


def absorption_like(y, mode: str, percent: bool) -> np.ndarray:
    """A quantity proportional to the absorption coefficient α: A (from T or A), or F(R) (from R or F(R)).

    Absolute α needs the thickness; the Tauc extrapolation to the band gap does not, so the
    proportionality constant is dropped.
    """
    _check_mode(mode)
    if mode in ("T", "A"):
        return convert_y(y, mode, percent, "A")
    return convert_y(y, mode, percent, "KM")


def tauc_transform(x_nm, y, mode: str, percent: bool, transition: str = "direct", details: bool = False):
    """(hν in eV, (αhν)^(1/n)) for a Tauc plot; points ordered by increasing energy.

    A negative absorption-like value (absorbance or F(R) below zero, i.e. below the instrument's baseline)
    is set to 0 before the power, since a fractional power of a negative number does not exist. With
    ``details=True`` a third array marks those points so that the app can report them.
    """
    if transition not in TAUC_EXPONENTS:
        raise ValueError(f"Unknown transition '{transition}'.")
    x_nm = np.asarray(x_nm, dtype=float)
    alpha = absorption_like(y, mode, percent)
    energy = EV_NM / x_nm
    product = alpha * energy
    clipped = np.isfinite(product) & (product < 0)
    with np.errstate(invalid="ignore"):
        value = np.power(np.where(clipped, 0.0, product), TAUC_EXPONENTS[transition])
    order = np.argsort(energy, kind="stable")
    if details:
        return energy[order], value[order], clipped[order]
    return energy[order], value[order]


def line_fit(energy, value, e_low: float, e_high: float) -> dict:
    """Ordinary least-squares line through the finite points with e_low ≤ hν ≤ e_high, with its statistics.

    Returns {'ok', 'reason', 'n', 'slope', 'intercept', 'eg' (zero crossing), 'r2', 'se_slope', 'se_intercept',
    'se_eg', 'curvature_pct', 'e_low', 'e_high', 'e_min', 'e_max'}. 'ok' is False with a reason when fewer than
    three points lie in the range ('points') or the slope is not positive ('slope'); no numbers are made up then.
    se_eg propagates the slope/intercept covariance (σ² from the residuals, n − 2 degrees of freedom); it treats
    the residuals as independent, so it is a lower bound when they are correlated (e.g. after smoothing).
    curvature_pct is the amplitude of a quadratic fitted to the residuals, as a percentage of the line's rise
    over the fitted points (needs four points).
    """
    energy, value = np.asarray(energy, dtype=float), np.asarray(value, dtype=float)
    if not (math.isfinite(e_low) and math.isfinite(e_high)) or e_low >= e_high:
        raise ValueError("The fit range must be two increasing finite energies.")
    inside = (energy >= e_low) & (energy <= e_high) & np.isfinite(value) & np.isfinite(energy)
    n = int(inside.sum())
    result = {"ok": False, "reason": "", "n": n, "e_low": float(e_low), "e_high": float(e_high)}
    if n < 3:
        result["reason"] = "points"
        return result
    e, v = energy[inside], value[inside]
    e_mean, v_mean = float(e.mean()), float(v.mean())
    sxx = float(np.sum((e - e_mean) ** 2))
    if sxx <= 0:
        result["reason"] = "points"
        return result
    slope = float(np.sum((e - e_mean) * (v - v_mean)) / sxx)
    intercept = v_mean - slope * e_mean
    result.update(slope=slope, intercept=intercept, e_min=float(e.min()), e_max=float(e.max()))
    if not slope > 0:
        result["reason"] = "slope"
        return result
    residuals = v - (slope * e + intercept)
    ssr = float(np.sum(residuals ** 2))
    total = float(np.sum((v - v_mean) ** 2))
    sigma2 = ssr / (n - 2) if n > 2 else math.nan
    var_s = sigma2 / sxx
    var_c = sigma2 * (1.0 / n + e_mean ** 2 / sxx)
    cov_sc = -e_mean * sigma2 / sxx
    eg = -intercept / slope
    var_eg = var_c / slope ** 2 + (intercept ** 2 / slope ** 4) * var_s - 2.0 * intercept / slope ** 3 * cov_sc
    curvature = math.nan
    if n >= 4:
        half = (float(e.max()) - float(e.min())) / 2.0
        t = (e - (float(e.max()) + float(e.min())) / 2.0) / half
        q2 = float(np.polyfit(t, residuals, 2)[0])
        rise = slope * (float(e.max()) - float(e.min()))
        curvature = 100.0 * abs(q2) / rise if rise > 0 else math.nan
    result.update(ok=True, eg=float(eg), r2=1.0 - ssr / total if total > 0 else 1.0,
                  se_slope=math.sqrt(var_s), se_intercept=math.sqrt(var_c), se_eg=math.sqrt(max(var_eg, 0.0)),
                  curvature_pct=curvature)
    return result


def tauc_fit(energy, value, e_low: float, e_high: float) -> dict | None:
    """A least-squares line through the points with e_low ≤ hν ≤ e_high, extrapolated to zero.

    Returns the line_fit dict (slope, intercept, eg, r2, n, standard errors, …) or None when fewer than
    three points lie in the range or the slope is not positive (no absorption edge there).
    """
    fit = line_fit(energy, value, e_low, e_high)
    return fit if fit["ok"] else None


def range_dependence(energy, value, e_low: float, e_high: float, fraction: float = 0.1) -> dict:
    """E_g when each end of the fit range moves by ±fraction of its width (four refits).

    Returns {'eg', 'variants': [(low, high, eg or None)], 'delta' (largest |change|, NaN if no refit worked)}.
    """
    base = tauc_fit(energy, value, e_low, e_high)
    width = e_high - e_low
    step = fraction * width
    variants = []
    for low, high in ((e_low - step, e_high), (e_low + step, e_high), (e_low, e_high - step), (e_low, e_high + step)):
        fit = tauc_fit(energy, value, low, high) if low < high else None
        variants.append((float(low), float(high), fit["eg"] if fit else None))
    shifts = [abs(eg - base["eg"]) for _, _, eg in variants if eg is not None] if base else []
    return {"eg": base["eg"] if base else math.nan, "variants": variants, "delta": max(shifts) if shifts else math.nan}


def baseline_intersection(energy, value, edge: dict, b_low: float, b_high: float) -> dict:
    """E_g as the crossing of the edge line with a line fitted below the edge (the baseline method).

    With sub-gap absorption the edge line's zero crossing lies below the gap; the crossing with the
    sloping baseline corrects for it (Makuła, Pacia & Macyk, J. Phys. Chem. Lett. 9, 6814 (2018)).
    Returns {'ok', 'reason', 'eg', 'baseline' (line_fit dict)}; reasons: 'edge' (no edge fit), 'overlap'
    (baseline range reaches into the fit range), 'points', 'parallel' (baseline not flatter than the edge).
    """
    result = {"ok": False, "reason": "", "eg": math.nan, "baseline": None}
    if not edge or not edge.get("ok"):
        result["reason"] = "edge"
        return result
    if not b_low < b_high:
        raise ValueError("The baseline range must be two increasing finite energies.")
    if b_high > edge["e_low"]:
        result["reason"] = "overlap"
        return result
    inside = (np.asarray(energy) >= b_low) & (np.asarray(energy) <= b_high) & np.isfinite(np.asarray(value, dtype=float))
    if int(inside.sum()) < 3:
        result["reason"] = "points"
        return result
    e, v = np.asarray(energy, dtype=float)[inside], np.asarray(value, dtype=float)[inside]
    e_mean = float(e.mean())
    sxx = float(np.sum((e - e_mean) ** 2))
    slope = float(np.sum((e - e_mean) * (v - v.mean())) / sxx) if sxx > 0 else math.nan
    intercept = float(v.mean()) - slope * e_mean
    baseline = {"slope": slope, "intercept": intercept, "n": int(inside.sum()), "e_low": float(b_low), "e_high": float(b_high)}
    result["baseline"] = baseline
    if not math.isfinite(slope) or slope >= edge["slope"]:
        result["reason"] = "parallel"
        return result
    result.update(ok=True, eg=float((intercept - edge["intercept"]) / (edge["slope"] - slope)))
    return result


# ------------------------------------------------------------------------------------------- processing
def smooth(y, window: int = 11, order: int = 3) -> np.ndarray:
    """Savitzky–Golay smoothing; the window is made odd and larger than the order."""
    y = np.asarray(y, dtype=float)
    window = int(window)
    order = int(order)
    if window % 2 == 0:
        window += 1
    if window <= order:
        window = order + 2 if (order + 2) % 2 else order + 3
    if len(y) <= window:
        return y.copy()
    from scipy.signal import savgol_filter
    return savgol_filter(y, window, order)


def normalization_affine(x_nm, y, mode: str = "none", window=None, at: float | None = None) -> dict:
    """How ``normalize`` scales a curve: y_norm = scale · y + shift, the mode actually applied, and a note
    when it could not do what was asked ('window' without points falls back to 'max'; 'at' outside the
    data or at a zero value, and a zero maximum or area, leave the curve unscaled)."""
    x_nm, y = np.asarray(x_nm, dtype=float), np.asarray(y, dtype=float)
    result = {"scale": 1.0, "shift": 0.0, "applied": "none", "requested": mode, "note": ""}
    if mode == "none" or not len(y):
        return result
    finite = np.isfinite(y)
    if not finite.any():
        result["note"] = "no finite values"
        return result
    if mode == "max":
        top = float(np.max(np.abs(y[finite])))
        if top > 0:
            result.update(scale=1.0 / top, applied="max")
        else:
            result["note"] = "maximum is 0"
        return result
    if mode == "window":
        if window is None:
            out = normalization_affine(x_nm, y, "max")
            out.update(requested="window", note="no window given; maximum of the whole curve used")
            return out
        lo, hi = sorted((float(window[0]), float(window[1])))
        inside = finite & (x_nm >= lo) & (x_nm <= hi)
        if not inside.any():
            out = normalization_affine(x_nm, y, "max")
            out.update(requested="window", note=f"no points within {lo:g}–{hi:g} nm; maximum of the whole curve used")
            return out
        top = float(np.max(np.abs(y[inside])))
        if top > 0:
            result.update(scale=1.0 / top, applied="window")
        else:
            result["note"] = "maximum within the window is 0"
        return result
    if mode == "minmax":
        low, high = float(np.min(y[finite])), float(np.max(y[finite]))
        if high > low:
            result.update(scale=1.0 / (high - low), shift=-low / (high - low), applied="minmax")
        else:
            result.update(shift=-low, applied="minmax", note="constant curve; only shifted to 0")
        return result
    if mode == "at":
        if at is None:
            out = normalization_affine(x_nm, y, "max")
            out.update(requested="at", note="no wavelength given; maximum of the whole curve used")
            return out
        value = interpolate_at(x_nm[finite], y[finite], float(at))
        if math.isfinite(value) and value != 0:
            result.update(scale=1.0 / value, applied="at")
        elif not math.isfinite(value):
            result["note"] = f"{float(at):g} nm is outside the data; not normalised"
        else:
            result["note"] = f"the value at {float(at):g} nm is 0; not normalised"
        return result
    if mode == "area":
        order = np.argsort(x_nm)
        area = float(_trapz(np.abs(y[order][finite[order]]), x_nm[order][finite[order]]))
        if area > 0:
            result.update(scale=1.0 / area, applied="area")
        else:
            result["note"] = "area is 0"
        return result
    raise ValueError(f"Unknown normalisation '{mode}'.")


def normalize(x_nm, y, mode: str = "none", window=None, at: float | None = None) -> np.ndarray:
    """Scale a curve: 'none', 'max' (maximum = 1), 'window' (maximum within window = 1), 'minmax'
    (minimum 0, maximum 1), 'at' (value at wavelength ``at`` = 1), 'area' (unit area)."""
    y = np.asarray(y, dtype=float)
    affine = normalization_affine(x_nm, y, mode, window, at)
    if affine["scale"] == 1.0 and affine["shift"] == 0.0:
        return y.copy()
    return affine["scale"] * y + affine["shift"]


def interpolate_at(x, y, x0: float) -> float:
    """The linearly interpolated value at x0 (from the finite points), or NaN outside the data."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if not len(x) or x0 < x[0] or x0 > x[-1]:
        return math.nan
    return float(np.interp(x0, x, y))


def detect_peaks(x, y, prominence_fraction: float = 0.05, min_distance: float = 10.0, kind: str = "max") -> np.ndarray:
    """Indices of local maxima (or minima, kind='min') by prominence relative to the curve's span,
    at least ``min_distance`` apart in the units of x."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.all():
        # Peaks of the finite points only (missing points are gaps); indices refer to the full arrays.
        positions = np.flatnonzero(finite)
        return positions[detect_peaks(x[finite], y[finite], prominence_fraction, min_distance, kind)]
    if len(y) < 3 or np.ptp(y) == 0:
        return np.array([], dtype=int)
    from scipy.signal import find_peaks
    signal = -y if kind == "min" else y
    peaks, properties = find_peaks(signal, prominence=float(prominence_fraction) * float(np.ptp(y)))
    ranked = sorted(range(len(peaks)), key=lambda j: (-properties["prominences"][j], x[peaks[j]]))
    kept: list[int] = []
    for j in ranked:
        candidate = int(peaks[j])
        if all(abs(x[candidate] - x[other]) >= min_distance for other in kept):
            kept.append(candidate)
    return np.asarray(sorted(kept), dtype=int)


# ------------------------------------------------------------------------------------------- luminous / solar averages
@lru_cache(maxsize=None)
def photopic_table() -> tuple[np.ndarray, np.ndarray]:
    """CIE 1931 2° ȳ(λ) at 1 nm (360–830 nm)."""
    return _read_table(DATA_DIR / "cie1931_ybar.csv")


@lru_cache(maxsize=None)
def am15g_table() -> tuple[np.ndarray, np.ndarray]:
    """ASTM G173-03 global tilt irradiance (W m⁻² nm⁻¹), 280–4000 nm."""
    return _read_table(DATA_DIR / "astm_g173_global_tilt.csv")


def _read_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#") or not line[0].isdigit():
                continue
            a, b = line.split(",")[:2]
            rows.append((float(a), float(b)))
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


WEIGHTED_BANDS = {
    # name: (weight, low nm, high nm)
    "lum": ("photopic", 380.0, 780.0),
    "sol": ("am15g", 300.0, 2500.0),
    "vis": ("am15g", 380.0, 780.0),
    "nir": ("am15g", 780.0, 2500.0),
    "uv": ("am15g", 300.0, 380.0),
}


def weighted_average(x_nm, y, weight: str, low: float, high: float) -> tuple[float, float]:
    """(average, coverage) — see weighted_average_detail."""
    detail = weighted_average_detail(x_nm, y, weight, low, high)
    return detail["value"], detail["coverage"]


def weighted_average_detail(x_nm, y, weight: str, low: float, high: float) -> dict:
    """∫ w(λ) y(λ) dλ / ∫ w(λ) dλ over [low, high] on a 1 nm grid, and the fraction of that band the data covers.

    ``weight`` is 'photopic' (CIE ȳ), 'am15g' (ASTM G173 global tilt) or 'none' (every nm counts the same: the
    plain average of the interpolated spectrum over the band); the spectrum is interpolated onto
    the grid, and where it does not reach, the band is truncated to the covered part (``coverage`` tells
    how much, 1.0 when the data covers the whole band). Returns {'value', 'coverage', 'covered' (low, high)
    or None, 'out_of_range' (measured points within the covered band outside 0–1), 'points' (measured
    points within it)}.
    """
    empty = {"value": math.nan, "coverage": 0.0, "covered": None, "out_of_range": 0, "points": 0}
    x_nm, y = np.asarray(x_nm, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(x_nm, kind="stable")
    x_nm, y = x_nm[order], y[order]
    finite = np.isfinite(y)
    x_nm, y = x_nm[finite], y[finite]
    if len(x_nm) < 2:
        return empty
    if weight == "none":
        wx, wy = np.array([low, high], dtype=float), np.ones(2)
    elif weight in ("photopic", "am15g"):
        wx, wy = photopic_table() if weight == "photopic" else am15g_table()
    else:
        raise ValueError(f"Unknown weighting: {weight!r}")
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        return empty
    lo, hi = max(low, float(x_nm[0]), float(wx[0])), min(high, float(x_nm[-1]), float(wx[-1]))
    if hi - lo < 1.0:
        return empty
    grid = np.arange(math.ceil(lo), math.floor(hi) + 1, 1.0)
    if len(grid) < 2:
        return empty
    w = np.interp(grid, wx, wy)
    v = np.interp(grid, x_nm, y)
    denominator = float(_trapz(w, grid))
    if denominator <= 0:
        return empty
    coverage = (float(grid[-1]) - float(grid[0])) / (high - low)
    inside = (x_nm >= grid[0]) & (x_nm <= grid[-1])
    return {"value": float(_trapz(w * v, grid)) / denominator, "coverage": min(1.0, coverage),
            "covered": (float(grid[0]), float(grid[-1])), "points": int(inside.sum()),
            "out_of_range": int(((y < 0) | (y > 1))[inside].sum())}


AVERAGE_WEIGHTS = ("none", "photopic", "am15g")


def band_label(low: float, high: float, weight: str) -> str:
    """Column name of a chosen-range average: '400–700' (plain), '400–700 ȳ', '400–700 AM1.5G'."""
    text = f"{low:g}–{high:g}"
    return text + {"none": "", "photopic": " ȳ", "am15g": " AM1.5G"}[weight]


def optical_indices(x_nm, y, mode: str, percent: bool, extra_bands: dict | None = None) -> dict:
    """T_lum, T_sol, T_vis, T_nir, T_uv (as fractions) and their band coverages; for reflectance data the same
    averages of R. Returns {'quantity': 'T' or 'R', 'values': {name: value}, 'coverage': {name: fraction}, 'labels': {name: text}}.

    ``extra_bands`` adds averages over chosen ranges, {name: (weight, low nm, high nm)}, after the fixed bands."""
    _check_mode(mode)
    if mode in ("T", "A"):
        fraction, quantity = transmittance_fraction(y, mode, percent), "T"
    else:
        fraction, quantity = reflectance_fraction(y, mode, percent), "R"
    values, coverage, covered, out_of_range, labels, bands = {}, {}, {}, {}, {}, {}
    for name, (weight, low, high) in {**WEIGHTED_BANDS, **(extra_bands or {})}.items():
        detail = weighted_average_detail(x_nm, fraction, weight, low, high)
        values[name], coverage[name] = detail["value"], detail["coverage"]
        covered[name], out_of_range[name] = detail["covered"], detail["out_of_range"]
        labels[name] = name if name in WEIGHTED_BANDS else band_label(low, high, weight)
        bands[name] = {"weight": weight, "low_nm": low, "high_nm": high}
    return {"quantity": quantity, "values": values, "coverage": coverage, "covered": covered, "out_of_range": out_of_range,
            "labels": labels, "bands": bands}
