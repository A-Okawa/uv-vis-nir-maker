"""Conversions, Tauc fits, smoothing, normalisation, peaks and the luminous / solar averages."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
import uvvis_processing as P
import uvvis_qc as QC


class ConversionTests(unittest.TestCase):
    def test_transmittance_absorbance_round_trip(self):
        t = np.array([10.0, 50.0, 100.0])
        a = P.convert_y(t, "T", True, "A")
        np.testing.assert_allclose(a, [1.0, math.log10(2), 0.0], atol=1e-12)
        np.testing.assert_allclose(P.convert_y(a, "A", False, "T", True), t)
        np.testing.assert_allclose(P.convert_y(np.array([0.5]), "T", False, "T", True), [50.0])
        self.assertTrue(np.isnan(P.convert_y(np.array([0.0, -1.0]), "T", True, "A")).all(), "T ≤ 0 has no absorbance: NaN, not a stand-in value")
        np.testing.assert_array_equal(P.invalid_for_conversion([0.0, -1.0, 50.0], "T", True, "A"), [True, True, False])

    def test_reflectance_kubelka_munk_round_trip(self):
        r = np.array([5.0, 50.0, 100.0])
        f = P.kubelka_munk(r)
        np.testing.assert_allclose(f, [(0.95 ** 2) / 0.1, 0.25, 0.0])
        np.testing.assert_allclose(P.convert_y(f, "KM", False, "R", True), r, atol=1e-9)
        self.assertTrue(np.isnan(P.convert_y([0.0, 100.5], "R", True, "KM")).all(), "R ≤ 0 and R > 100 % have no F(R)")
        self.assertTrue(np.isnan(P.convert_y([-0.1], "KM", False, "R", True)).all(), "F(R) < 0 has no reflectance")

    def test_transmission_and_reflection_do_not_mix(self):
        with self.assertRaises(ValueError):
            P.convert_y([50.0], "T", True, "R")
        with self.assertRaises(ValueError):
            P.convert_y([50.0], "R", True, "A")
        with self.assertRaises(ValueError):
            P.convert_y([50.0], "X", True, "A")

    def test_units_and_ranges(self):
        np.testing.assert_allclose(P.x_from_nm([400.0, 800.0], "eV"), [3.0996, 1.5498], atol=1e-4)
        np.testing.assert_allclose(P.x_from_nm([400.0], "cm-1"), [25000.0])
        np.testing.assert_allclose(P.x_from_nm([400.0], "um"), [0.4])
        np.testing.assert_allclose(P.x_to_nm(P.x_from_nm([400.0, 2500.0], "eV"), "eV"), [400.0, 2500.0])
        self.assertEqual(P.range_in_unit(300.0, 800.0, "eV"), (P.EV_NM / 800.0, P.EV_NM / 300.0))
        self.assertEqual(P.range_in_unit(300.0, 800.0, "nm"), (300.0, 800.0))
        with self.assertRaises(ValueError):
            P.x_from_nm([1.0], "Å")


class TaucTests(unittest.TestCase):
    def direct_gap_absorbance(self, eg=3.0):
        energy = np.linspace(2.0, 4.5, 251)
        alpha = np.where(energy > eg, np.sqrt(np.clip(energy - eg, 0, None)) / energy, 0.0)   # (αhν)² linear in hν above E_g
        return P.EV_NM / energy, 0.4 * alpha

    def test_direct_gap_is_recovered_by_extrapolation(self):
        x_nm, absorbance = self.direct_gap_absorbance(3.0)
        energy, value = P.tauc_transform(x_nm, absorbance, "A", False, "direct")
        self.assertTrue(np.all(np.diff(energy) > 0), "ordered by increasing energy")
        fit = P.tauc_fit(energy, value, 3.2, 4.2)
        self.assertAlmostEqual(fit["eg"], 3.0, places=3)
        self.assertGreater(fit["r2"], 0.9999)
        self.assertEqual(fit["n"], int(((energy >= 3.2) & (energy <= 4.2)).sum()))

    def test_fit_from_transmittance_and_reflectance_data_gives_the_same_gap(self):
        x_nm, absorbance = self.direct_gap_absorbance(3.0)
        transmittance = 100 * 10 ** (-absorbance)
        energy_t, value_t = P.tauc_transform(x_nm, transmittance, "T", True, "direct")
        self.assertAlmostEqual(P.tauc_fit(energy_t, value_t, 3.2, 4.2)["eg"], 3.0, places=3)
        reflectance = P.convert_y(absorbance, "KM", False, "R", True)              # F(R) ∝ α
        energy_r, value_r = P.tauc_transform(x_nm, reflectance, "R", True, "direct")
        self.assertAlmostEqual(P.tauc_fit(energy_r, value_r, 3.2, 4.2)["eg"], 3.0, places=3)

    def test_exponents_and_failed_fits(self):
        x_nm, absorbance = self.direct_gap_absorbance(3.0)
        energy, direct = P.tauc_transform(x_nm, absorbance, "A", False, "direct")
        _, indirect = P.tauc_transform(x_nm, absorbance, "A", False, "indirect")
        np.testing.assert_allclose(indirect, np.sqrt(np.sqrt(direct)), atol=1e-12)
        self.assertIsNone(P.tauc_fit(energy, direct, 2.0, 2.5), "flat region: no positive slope")
        self.assertIsNone(P.tauc_fit(energy, direct, 4.4, 4.41), "too few points")
        with self.assertRaises(ValueError):
            P.tauc_fit(energy, direct, 4.0, 3.0)
        with self.assertRaises(ValueError):
            P.tauc_transform(x_nm, absorbance, "A", False, "quartic")


class ProcessingTests(unittest.TestCase):
    def test_smoothing_keeps_a_polynomial_and_handles_short_inputs(self):
        x = np.linspace(0, 1, 101)
        y = 2 + 3 * x - x ** 2
        np.testing.assert_allclose(P.smooth(y, 11, 3), y, atol=1e-10)
        short = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(P.smooth(short, 11, 3), short)
        np.testing.assert_allclose(P.smooth(y, 10, 3), y, atol=1e-10)                 # even windows are made odd

    def test_normalisation_modes(self):
        x = np.arange(400.0, 801.0, 100.0)
        y = np.array([2.0, 4.0, 8.0, 4.0, 2.0])
        np.testing.assert_allclose(P.normalize(x, y, "max"), y / 8)
        np.testing.assert_allclose(P.normalize(x, y, "window", window=(400, 500)), y / 4)
        np.testing.assert_allclose(P.normalize(x, y, "minmax"), (y - 2) / 6)
        np.testing.assert_allclose(P.normalize(x, y, "at", at=550.0), y / 6.0)
        self.assertAlmostEqual(float(np.trapz(P.normalize(x, y, "area"), x)) if hasattr(np, "trapz") else float(np.trapezoid(P.normalize(x, y, "area"), x)), 1.0)
        np.testing.assert_array_equal(P.normalize(x, y, "none"), y)
        np.testing.assert_allclose(P.normalize(x, y, "at", at=10.0), y, err_msg="outside the data: unchanged")
        with self.assertRaises(ValueError):
            P.normalize(x, y, "rms")

    def test_peaks_maxima_and_minima(self):
        x = np.arange(10.0)
        y = np.array([0, 1, 0, 0, 3, 0, 0, 2, 0, 0.0])
        self.assertEqual(P.detect_peaks(x, y, 0.1, 2.0).tolist(), [1, 4, 7])
        self.assertEqual(P.detect_peaks(x, y, 0.5, 2.0).tolist(), [4, 7])
        self.assertEqual(P.detect_peaks(x, -y, 0.1, 2.0, kind="min").tolist(), [1, 4, 7])
        self.assertEqual(P.detect_peaks(x, y, 0.1, 5.0).tolist(), [4], "separation keeps the most prominent")
        self.assertEqual(P.detect_peaks(x, np.zeros(10), 0.1, 1.0).tolist(), [])


class WeightingTests(unittest.TestCase):
    def test_tables(self):
        wl, ybar = P.photopic_table()
        self.assertEqual((wl[0], wl[-1], len(wl)), (360.0, 830.0, 471))
        self.assertEqual(float(ybar[np.argmax(ybar)]), 1.0)
        self.assertEqual(float(wl[np.argmax(ybar)]), 555.0)
        wl, irradiance = P.am15g_table()
        self.assertEqual((wl[0], wl[-1], len(wl)), (280.0, 4000.0, 2002))
        trapz = getattr(np, "trapezoid", None) or np.trapz
        self.assertAlmostEqual(float(trapz(irradiance, wl)), 1000.37, delta=0.5, msg="the global tilt spectrum integrates to about 1000 W/m²")

    def test_flat_step_and_partial_spectra(self):
        x = np.arange(200.0, 2600.0, 1.0)
        flat = P.optical_indices(x, np.full_like(x, 50.0), "T", True)
        self.assertEqual(flat["quantity"], "T")
        for name, value in flat["values"].items():
            self.assertAlmostEqual(value, 0.5, places=9, msg=name)
            self.assertEqual(flat["coverage"][name], 1.0)
        step = P.optical_indices(x, np.where(x < 780, 100.0, 0.0), "T", True)
        self.assertAlmostEqual(step["values"]["lum"], 1.0, places=6)
        self.assertAlmostEqual(step["values"]["nir"], 0.0, places=9)
        self.assertAlmostEqual(step["values"]["uv"], 1.0, places=9)
        self.assertLess(step["values"]["sol"], step["values"]["vis"])
        absorbance = P.optical_indices(x, np.full_like(x, math.log10(2)), "A", False)
        self.assertAlmostEqual(absorbance["values"]["sol"], 0.5, places=9, msg="A = log10 2 is T = 50 %")
        reflectance = P.optical_indices(x, np.full_like(x, 0.25), "KM", False)
        self.assertEqual(reflectance["quantity"], "R")
        self.assertAlmostEqual(reflectance["values"]["nir"], 0.5, places=9, msg="F(R) = 0.25 is R = 50 %")
        value, coverage = P.weighted_average(x[:600], np.full(600, 50.0), "am15g", 300.0, 2500.0)
        self.assertAlmostEqual(value, 50.0)
        self.assertAlmostEqual(coverage, (799 - 300) / 2200)
        self.assertTrue(math.isnan(P.weighted_average(x[:2], [1.0, 2.0], "photopic", 380.0, 780.0)[0]))


    def test_plain_average_over_a_chosen_range(self):
        # Synthetic: R rises linearly 20 % → 80 % from 400 to 700 nm; the plain mean is 50 % by construction.
        x = np.arange(300.0, 801.0, 1.0)
        r = np.clip(20.0 + (x - 400.0) * 0.2, 20.0, 80.0)
        result = P.optical_indices(x, r, "R", True, {"avg": ("none", 400.0, 700.0)})
        self.assertEqual(result["labels"]["avg"], "400–700")
        self.assertAlmostEqual(result["values"]["avg"], 0.5, places=12)
        self.assertEqual((result["coverage"]["avg"], result["covered"]["avg"]), (1.0, (400.0, 700.0)))
        self.assertEqual(list(result["values"])[:5], list(P.WEIGHTED_BANDS), "the fixed bands stay first and unchanged")
        # Uneven spacing: dense points at the low end do not pull the average down (it is an integral, not a point mean).
        xs = np.r_[np.arange(400.0, 450.0, 0.5), np.arange(450.0, 701.0, 10.0)]
        rs = 20.0 + (xs - 400.0) * 0.2
        self.assertAlmostEqual(P.optical_indices(xs, rs, "R", True, {"avg": ("none", 400.0, 700.0)})["values"]["avg"], 0.5, places=9)
        self.assertLess(float(np.mean(rs)) / 100, 0.45, "a plain mean of the points would be biased here")

    def test_weighted_partial_and_reversed_ranges(self):
        x = np.arange(300.0, 801.0, 1.0)
        flat = P.optical_indices(x, np.full_like(x, 30.0), "R", True,
                                 {"a": ("photopic", 400.0, 700.0), "b": ("am15g", 400.0, 700.0)})
        self.assertAlmostEqual(flat["values"]["a"], 0.3, places=9)
        self.assertAlmostEqual(flat["values"]["b"], 0.3, places=9)
        self.assertEqual((flat["labels"]["a"], flat["labels"]["b"]), ("400–700 ȳ", "400–700 AM1.5G"))
        partial = P.optical_indices(x[x >= 500], np.full(int((x >= 500).sum()), 30.0), "R", True, {"avg": ("none", 400.0, 700.0)})
        self.assertAlmostEqual(partial["coverage"]["avg"], 200 / 300)
        self.assertEqual(partial["covered"]["avg"], (500.0, 700.0), "the covered part is reported, not hidden")
        reversed_range = P.optical_indices(x, np.full_like(x, 30.0), "R", True, {"avg": ("none", 700.0, 400.0)})
        self.assertTrue(math.isnan(reversed_range["values"]["avg"]), "ends the wrong way round give no value")
        with self.assertRaises(ValueError):
            P.weighted_average_detail(x, np.full_like(x, 0.3), "cie", 400.0, 700.0)
        over = P.optical_indices(x, np.where(x < 450, 105.0, 50.0), "R", True, {"avg": ("none", 400.0, 700.0)})
        self.assertEqual(over["out_of_range"]["avg"], 50, "points above 100 % between 400 and 449 nm are counted")
        checks = {c.key: c for c in QC.index_checks(partial)}
        self.assertEqual(checks["index_avg"].status, QC.CAUTION)
        self.assertIn("R_400–700", checks["index_avg"].item[1])


    def test_log_inverse_reflectance(self):
        # Synthetic: R = 50 %, 10 %, 100 %, 200 % written as log10(1/R).
        lr = np.array([math.log10(2), 1.0, 0.0, -math.log10(2)])
        np.testing.assert_allclose(P.convert_y(lr, "LR", False, "R", True), [50.0, 10.0, 100.0, 200.0])
        km = P.convert_y(lr, "LR", False, "KM")
        np.testing.assert_allclose(km[:3], [0.25, 0.81 / 0.2, 0.0])
        self.assertTrue(math.isnan(km[3]), "R > 100 % has no F(R)")
        self.assertEqual(P.invalid_for_conversion(lr, "LR", False, "KM").tolist(), [False, False, False, True])
        self.assertEqual(P.invalid_for_conversion(lr, "LR", False, "R").tolist(), [False] * 4)
        with self.assertRaises(ValueError):
            P.convert_y(lr, "LR", False, "A")
        with self.assertRaises(ValueError):
            P.convert_y(lr, "A", False, "LR")
        x = np.arange(300.0, 801.0, 1.0)
        r = 20.0 + 0.1 * (x - 300.0)
        same = P.optical_indices(x, -np.log10(r / 100), "LR", False, {"avg": ("none", 400.0, 700.0)})
        ref = P.optical_indices(x, r, "R", True, {"avg": ("none", 400.0, 700.0)})
        self.assertEqual(same["quantity"], "R")
        self.assertAlmostEqual(same["values"]["avg"], ref["values"]["avg"], places=12)
        e1, v1 = P.tauc_transform(x, -np.log10(r / 100), "LR", False)
        e2, v2 = P.tauc_transform(x, r, "R", True)
        np.testing.assert_allclose(v1, v2, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
