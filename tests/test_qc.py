"""Quality checks and fit statistics on synthetic data whose answers are known.

All inputs are generated here (synthetic); none is a measurement.
"""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
import uvvis_processing as P
import uvvis_qc as Q
from uvvis_io import read_spectra

EV = P.EV_NM
T = dict(Q.DEFAULT_THRESHOLDS)


def direct_gap(eg=3.0, k=0.16, background=None, energies=None):
    """(hν, (αhν)²) of an ideal direct gap: (αhν)² = k (hν − E_g) above E_g, plus an optional background line in Tauc space."""
    e = np.linspace(2.0, 4.5, 251) if energies is None else energies
    value = np.where(e > eg, k * (e - eg), 0.0)
    if background is not None:
        value = value + background[0] + background[1] * e
    return e, value


def tauc(fit, dependence=None, **kw):
    args = dict(range_chosen=True, mode="A", max_absorbance=1.0, clipped_in_range=0, missing_in_range=0, transition="direct")
    args.update(kw)
    return Q.tauc_checks(fit, dependence, T, **args)


def statuses(checks):
    return {c.key: c.status for c in checks}


class OverallTests(unittest.TestCase):
    def test_worst_item_decides_and_unevaluated_required_items_block_pass(self):
        c = lambda status, required=True: Q.Check("k", ("", ""), status, required=required)
        self.assertEqual(Q.overall([c(Q.PASS), c(Q.PASS)]), Q.PASS)
        self.assertEqual(Q.overall([c(Q.PASS)] * 20 + [c(Q.FAIL)]), Q.FAIL, "a bad item is not offset by good ones")
        self.assertEqual(Q.overall([c(Q.PASS), c(Q.WARNING), c(Q.CAUTION)]), Q.WARNING)
        self.assertEqual(Q.overall([c(Q.PASS), c(Q.NOT_EVALUATED)]), Q.NOT_EVALUATED, "a required item left unevaluated is not PASS")
        self.assertEqual(Q.overall([c(Q.PASS), c(Q.NOT_EVALUATED, required=False)]), Q.PASS, "reference items do not decide")
        self.assertEqual(Q.overall([c(Q.CAUTION), c(Q.NOT_EVALUATED)]), Q.NOT_EVALUATED)
        self.assertEqual(Q.overall([c(Q.PASS), c(Q.CAUTION, required=False)]), Q.CAUTION, "a flagged reference item still shows")
        self.assertEqual(Q.overall([]), Q.NOT_EVALUATED, "nothing evaluated is not PASS")

    def test_thresholds_fall_back_to_the_provisional_defaults(self):
        self.assertEqual(Q.thresholds_from({}), Q.DEFAULT_THRESHOLDS)
        got = Q.thresholds_from({"qc_abs_max": 2.0, "qc_fit_min_points": 1, "qc_eg_shift_caution": float("nan")})
        self.assertEqual(got["abs_max"], 2.0)
        self.assertEqual(got["fit_min_points"], 10, "out of bounds: default kept")
        self.assertEqual(got["eg_shift_caution"], 0.05)

    def test_ranges_text(self):
        x = np.arange(300.0, 320.0, 1.0)
        mask = (x < 303) | (x == 310)
        self.assertEqual(Q.ranges_text(x, mask), "300–302 nm (3), 310 nm (1)")
        self.assertEqual(Q.ranges_text(x, np.zeros(20, bool)), "")


class KnownAnswerTests(unittest.TestCase):
    def test_ideal_direct_gap_passes_with_exact_numbers(self):
        e, v = direct_gap(3.0)
        fit = P.line_fit(e, v, 3.3, 4.2)
        self.assertTrue(fit["ok"])
        self.assertAlmostEqual(fit["eg"], 3.0, places=10)
        self.assertAlmostEqual(fit["slope"], 0.16, places=10)
        self.assertLess(fit["se_eg"], 1e-9)
        self.assertLess(fit["curvature_pct"], 1e-6)
        dep = P.range_dependence(e, v, 3.3, 4.2)
        self.assertLess(dep["delta"], 1e-9)
        checks = tauc(fit, dep)
        self.assertEqual(Q.overall(checks), Q.PASS)
        self.assertEqual(statuses(checks)["r2"], Q.NOT_EVALUATED, "R² is shown but never decides")

    def test_indirect_gap(self):
        e = np.linspace(1.0, 2.5, 301)
        alpha_hv = np.where(e > 1.6, 0.3 * (e - 1.6) ** 2, 0.0)        # αhν ∝ (hν − E_g)²
        x_nm = EV / e
        energy, value = P.tauc_transform(x_nm, alpha_hv / e, "A", False, "indirect")
        fit = P.line_fit(energy, value, 1.8, 2.4)
        self.assertAlmostEqual(fit["eg"], 1.6, places=6)

    def test_background_lowers_the_axis_intercept_and_the_baseline_method_recovers_the_gap(self):
        e, v = direct_gap(3.0, background=(0.01, 0.004))                # sub-gap absorption, linear in Tauc space
        fit = P.line_fit(e, v, 3.3, 4.2)
        self.assertGreater(fit["r2"], 0.9999, "the edge is perfectly straight…")
        self.assertLess(fit["eg"], 2.95, "…yet the axis intercept is wrong")
        bl = P.baseline_intersection(e, v, fit, 2.2, 2.9)
        self.assertTrue(bl["ok"])
        self.assertAlmostEqual(bl["eg"], 3.0, places=9)
        checks = tauc(fit, P.range_dependence(e, v, 3.3, 4.2), baseline=bl)
        self.assertEqual(statuses(checks)["baseline"], Q.CAUTION, "the two E_g differ by more than the caution threshold")

    def test_standard_error_covers_the_true_gap_in_noisy_data(self):
        rng = np.random.default_rng(20261127)
        e, v = direct_gap(3.0)
        noisy = v + rng.normal(0.0, 0.004, len(v))
        fit = P.line_fit(e, noisy, 3.3, 4.2)
        self.assertGreater(fit["se_eg"], 0)
        self.assertLess(abs(fit["eg"] - 3.0), 4 * fit["se_eg"])
        self.assertTrue(math.isfinite(P.range_dependence(e, noisy, 3.3, 4.2)["delta"]))


class FailureTests(unittest.TestCase):
    def test_no_rising_edge_or_too_few_points_fail_without_numbers(self):
        e, v = direct_gap(3.0)
        flat = P.line_fit(e, v, 2.0, 2.8)
        self.assertFalse(flat["ok"])
        self.assertEqual(flat["reason"], "slope")
        self.assertNotIn("eg", flat, "no E_g is made up")
        self.assertIsNone(P.tauc_fit(e, v, 2.0, 2.8))
        checks = tauc(flat)
        self.assertEqual(Q.overall(checks), Q.FAIL)
        few = P.line_fit(e, v, 4.0, 4.015)
        self.assertEqual((few["ok"], few["reason"]), (False, "points"))
        falling = P.line_fit(e, -v, 3.3, 4.2)
        self.assertEqual(falling["reason"], "slope")
        with self.assertRaises(ValueError):
            P.line_fit(e, v, 4.2, 3.3)

    def test_range_including_the_foot_and_high_absorbance_warn(self):
        e, v = direct_gap(3.0, background=(0.0, 0.0))
        rounded = np.sqrt(v ** 2 + 0.003 ** 2)                          # a soft foot below the edge
        fit = P.line_fit(e, rounded, 2.9, 3.6)
        self.assertTrue(fit["ok"])
        checks = tauc(fit, P.range_dependence(e, rounded, 2.9, 3.6), max_absorbance=3.6)
        got = statuses(checks)
        self.assertEqual(got["eg_position"], Q.WARNING)
        self.assertEqual(got["absorbance"], Q.WARNING)
        self.assertEqual(Q.overall(checks), Q.WARNING)

    def test_curved_data_and_range_dependence_are_flagged_although_r2_is_high(self):
        e = np.linspace(2.0, 4.5, 251)
        v = np.clip(e - 3.0, 0.0, None) ** 1.5                          # the wrong exponent: curved in this plot
        fit = P.line_fit(e, v, 3.3, 4.2)
        self.assertGreater(fit["r2"], 0.99)
        self.assertGreater(abs(fit["eg"] - 3.0), 0.2, "E_g is wrong by more than 0.2 eV")
        dep = P.range_dependence(e, v, 3.3, 4.2)
        got = statuses(tauc(fit, dep))
        self.assertEqual(got["range_dependence"], Q.PASS, "a ±10 % range change does not reveal this case…")
        self.assertEqual(got["curvature"], Q.CAUTION, "…the curvature of the residuals does")
        self.assertNotEqual(Q.overall(tauc(fit, dep)), Q.PASS)

    def test_default_range_is_not_evaluated_and_reflectance_absorbance_limit_is_not_applied(self):
        e, v = direct_gap(3.0)
        fit = P.line_fit(e, v, 3.3, 4.2)
        checks = tauc(fit, P.range_dependence(e, v, 3.3, 4.2), range_chosen=False)
        self.assertEqual(Q.overall(checks), Q.NOT_EVALUATED)
        km = statuses(tauc(fit, P.range_dependence(e, v, 3.3, 4.2), mode="KM", max_absorbance=None))
        self.assertEqual(km["absorbance"], Q.NOT_EVALUATED)

    def test_negative_absorption_and_missing_points_in_the_range(self):
        e, v = direct_gap(3.0)
        fit = P.line_fit(e, v, 3.3, 4.2)
        got = statuses(tauc(fit, None, clipped_in_range=4, missing_in_range=2))
        self.assertEqual(got["clipped"], Q.WARNING)
        self.assertEqual(got["missing_in_range"], Q.CAUTION)
        self.assertEqual(got["range_dependence"], Q.NOT_EVALUATED)

    def test_baseline_method_failures(self):
        e, v = direct_gap(3.0)
        fit = P.line_fit(e, v, 3.3, 4.2)
        self.assertEqual(P.baseline_intersection(e, v, fit, 3.0, 3.5)["reason"], "overlap")
        self.assertEqual(P.baseline_intersection(e, v, fit, 2.0, 2.005)["reason"], "points")
        self.assertEqual(P.baseline_intersection(e, e.copy(), fit, 2.0, 2.8)["reason"], "parallel", "a baseline steeper than the edge has no crossing")
        self.assertEqual(P.baseline_intersection(e, v, {"ok": False}, 2.0, 2.8)["reason"], "edge")
        failed = statuses(tauc(fit, None, baseline=P.baseline_intersection(e, v, fit, 3.0, 3.5)))
        self.assertEqual(failed["baseline"], Q.FAIL)


class NumericalEdgeTests(unittest.TestCase):
    def test_conversions_never_return_stand_in_values(self):
        with np.errstate(all="raise"):
            a = P.convert_y(np.array([0.0, -2.0, 1e-300, 50.0, 100.0, 140.0]), "T", True, "A")
            km = P.convert_y(np.array([0.0, -1.0, 1e-12, 50.0, 100.0, 101.0]), "R", True, "KM")
            r = P.convert_y(np.array([-1.0, 0.0, 1e12]), "KM", False, "R")
        self.assertTrue(np.isnan(a[:2]).all())
        self.assertAlmostEqual(a[2], 302.0, places=6)
        self.assertAlmostEqual(a[5], -math.log10(1.4), msg="T > 100 % is converted as it is (and flagged by the input check)")
        self.assertTrue(np.isnan(km[[0, 1, 5]]).all())
        self.assertTrue(np.isfinite(km[2]))
        self.assertTrue(np.isnan(r[0]))
        self.assertEqual(r[1], 1.0)
        self.assertAlmostEqual(r[2] * 2e12, 1.0, places=6, msg="R ≈ 1/(2 F) for large F, without cancellation")

    def test_normalisation_reports_what_it_could_not_do(self):
        x = np.array([400.0, 500.0, 600.0])
        zero = P.normalization_affine(x, np.zeros(3), "max")
        self.assertEqual((zero["applied"], zero["note"]), ("none", "maximum is 0"))
        outside = P.normalization_affine(x, np.array([1.0, 2.0, 3.0]), "at", at=900.0)
        self.assertEqual(outside["applied"], "none")
        self.assertIn("outside", outside["note"])
        at_zero = P.normalization_affine(x, np.array([0.0, 2.0, 3.0]), "at", at=400.0)
        self.assertIn("is 0", at_zero["note"])
        window = P.normalization_affine(x, np.array([1.0, 2.0, 4.0]), "window", window=(700.0, 800.0))
        self.assertEqual((window["applied"], window["requested"]), ("max", "window"))
        self.assertIn("no points", window["note"])
        constant = P.normalization_affine(x, np.full(3, 5.0), "minmax")
        self.assertEqual(constant["shift"], -5.0)
        self.assertIn("constant", constant["note"])
        check = Q.normalization_check(outside)
        self.assertEqual(check.status, Q.WARNING)
        self.assertIsNone(Q.normalization_check(P.normalization_affine(x, x, "none")))
        self.assertEqual(Q.normalization_check(P.normalization_affine(x, x, "max")).status, Q.PASS)

    def test_normalisation_is_an_exact_affine_map(self):
        x = np.linspace(400, 800, 41)
        y = 2 + np.sin(x / 50)
        y[5] = np.nan
        for mode, kw in (("max", {}), ("window", {"window": (500, 600)}), ("minmax", {}), ("at", {"at": 550.0}), ("area", {})):
            affine = P.normalization_affine(x, y, mode, **kw)
            np.testing.assert_allclose(P.normalize(x, y, mode, **kw), affine["scale"] * y + affine["shift"], err_msg=mode)

    def test_peaks_skip_missing_points(self):
        x = np.arange(10.0)
        y = np.array([0, 1, 0, np.nan, 3, 0, 0, 2, 0, 0.0])
        self.assertEqual(P.detect_peaks(x, y, 0.1, 1.0).tolist(), [1, 4, 7])


class InputCheckTests(unittest.TestCase):
    def read_one(self, text, name="synthetic.csv", **kw):
        return read_spectra(text.encode(), name, **kw)[0]

    def checks(self, spectrum, smoothing=False, mode=None, percent=None, source=None):
        m = spectrum.metadata
        return {c.key: c for c in Q.input_checks(m, spectrum.x, spectrum.y, mode or m["y_mode"], m["y_percent"] if percent is None else percent,
                                                  source or m["y_mode_source"], T, smoothing)}

    def test_clean_file(self):
        rows = "\n".join(f"{x},{50 + x / 100:.3f}" for x in range(300, 801, 5))
        got = self.checks(self.read_one("Wavelength (nm),%T\n" + rows))
        self.assertTrue(all(c.status == Q.PASS for k, c in got.items() if k != "snr"), {k: c.status for k, c in got.items()})
        self.assertEqual(Q.overall(list(got.values())), Q.PASS)

    def test_missing_values_duplicates_outliers_and_line_numbers(self):
        text = "Wavelength (nm),%T\n400,50\n410,\n420,52\n420,53\n430,250\n440,inf\n450,55\n460,-3\n470,56\n"
        spectrum = self.read_one(text)
        got = self.checks(spectrum)
        self.assertEqual(got["missing"].status, Q.CAUTION)
        self.assertEqual(got["missing"].location, "行 3, 7")
        self.assertEqual(got["duplicates"].status, Q.CAUTION)
        self.assertIn("420 nm", got["duplicates"].location)
        self.assertEqual(got["physical_range"].status, Q.CAUTION)
        self.assertEqual(got["physical_range"].value, "2")
        self.assertIn("430 nm (1)", got["physical_range"].location)
        self.assertIn(250.0, spectrum.y.tolist(), "the outlier is reported, not removed")

    def test_log_inverse_reflectance_set_by_hand(self):
        # Synthetic "Abs" export of a reflectance measurement; one value below 0 means R > 100 %.
        rows = "\n".join(f"{x},{0.3 - x / 5000:.4f}" for x in range(300, 1601, 10))
        got = self.checks(self.read_one("Wavelength (nm),Abs\n" + rows), mode="LR", percent=False, source="manual")
        self.assertEqual(got["value_kind"].status, Q.PASS)
        self.assertEqual(got["value_kind"].value, "LR")
        self.assertEqual(got["physical_range"].status, Q.CAUTION)
        self.assertEqual(got["physical_range"].criterion[1], "0 or more (R ≤ 100 %)")

    def test_few_points_and_uneven_spacing_with_smoothing(self):
        spectrum = self.read_one("Wavelength (nm),Abs\n400,0.1\n401,0.2\n405,0.3\n420,0.4\n500,0.5\n")
        self.assertEqual(self.checks(spectrum)["points"].status, Q.CAUTION)
        self.assertEqual(self.checks(spectrum)["spacing"].status, Q.CAUTION, "a gap far above the median spacing")
        self.assertEqual(self.checks(spectrum, smoothing=True)["spacing"].status, Q.WARNING)

    def test_guessed_and_letter_headers_warn_and_manual_choice_passes(self):
        spectrum = self.read_one("400 1.2\n500 2.5\n600 3.1\n", "synthetic_dark.txt")
        self.assertEqual(spectrum.metadata["y_mode_source"], "guessed")
        self.assertEqual(self.checks(spectrum)["value_kind"].status, Q.WARNING)
        self.assertEqual(self.checks(spectrum, mode="T", percent=True, source="manual")["value_kind"].status, Q.PASS)
        letter = read_spectra(b"Wavelength (nm),A,B\n400,12.0,30.0\n500,15.0,35.0\n", "synthetic_letters.csv")[0]
        self.assertEqual(letter.metadata["y_mode_source"], "header_letter")
        self.assertTrue(letter.metadata["y_mode_guessed"])
        self.assertEqual(self.checks(letter)["value_kind"].status, Q.WARNING)
        default = read_spectra(b"400 12\n500 15\n600 20\n", "synthetic_default.txt", default_y_mode=("R", True))[0]
        self.assertEqual(default.metadata["y_mode_source"], "input_default")
        self.assertEqual(self.checks(default)["value_kind"].status, Q.CAUTION)

    def test_split_rows_are_reported(self):
        spectra = read_spectra(b"nm\t%T\n400\t50\n410\t51\n420\tOVER\n430\t53\n440\t54\n", "synthetic_over.txt")
        self.assertEqual(len(spectra), 2)
        for spectrum in spectra:
            got = self.checks(spectrum)
            self.assertEqual(got["broken_rows"].status, Q.WARNING)
            self.assertIn("行 4: '420 OVER'", got["broken_rows"].location)

    def test_index_checks(self):
        x = np.arange(300.0, 901.0, 1.0)
        y = np.full_like(x, 50.0)
        y[100] = 103.0
        result = P.optical_indices(x, y, "T", True)
        got = {c.key: c for c in Q.index_checks(result)}
        self.assertEqual(got["index_vis"].status, Q.CAUTION, "one point above 100 %")
        self.assertEqual(got["index_sol"].status, Q.CAUTION, "the data stop at 900 nm")
        self.assertIn("300–900 nm", got["index_sol"].reason[0])
        self.assertEqual(got["index_standard"].status, Q.NOT_EVALUATED)
        self.assertFalse(got["index_standard"].required)


if __name__ == "__main__":
    unittest.main()
