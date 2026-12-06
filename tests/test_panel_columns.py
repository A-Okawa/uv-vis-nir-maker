"""Columns of panels (as in XRD Maker): spectra assigned to up to four columns, each drawn on its own.

All spectra here are synthetic (made in this file); none is a measurement.
"""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness
from palettes import GROUP_HUES, grouped_colors, palette_sequence
from project_io import decode_project


def six_reflectance_spectra() -> dict:
    """Six synthetic %R spectra (three samples × two sizes, say): tanh edges at different wavelengths."""
    x = np.arange(300.0, 1001.0, 5.0)
    names = ["A_fine", "A_coarse", "B_fine", "B_coarse", "C_fine", "C_coarse"]
    columns = [20 + 60 / (1 + np.exp(-(x - (420 + 40 * k)) / 25)) for k in range(6)]
    lines = ["Wavelength (nm)," + ",".join(names)]
    lines += [f"{xv:g}," + ",".join(f"{c[j]:.4f}" for c in columns) for j, xv in enumerate(x)]
    return {"six_R.csv": ("\n".join(lines) + "\n").encode("utf-8")}


BASE = {"input_y_mode": "R%"}


def short(label):
    """'six_R [A_fine]' → 'A_fine' (the file name is part of a spectrum's default label)."""
    return label.split("[")[-1].rstrip("]")


def three_columns(**extra):
    """Spectra 0–1 in column 1, 2–3 in column 2, 4–5 in column 3."""
    state = {**BASE, "panel_columns": 3, "panel_title_1": "Sample A", "panel_title_2": "Sample B", "panel_title_3": "Sample <i>C</i>"}
    state.update({f"col_{i}": i // 2 + 1 for i in range(6)})
    state.update(extra)
    return harness.report(harness.run_app(six_reflectance_spectra(), state))


class LayoutTests(unittest.TestCase):
    def test_one_column_is_the_usual_figure(self):
        r = harness.report(harness.run_app(six_reflectance_spectra(), dict(BASE)))
        self.assertEqual(len(r["mpl_panels"]), 1)
        self.assertEqual(r["mpl_panels"][0]["title"], "")
        self.assertEqual(len(r["mpl_panels"][0]["lines"]), 6)

    def test_each_column_draws_its_own_spectra_with_titles_and_one_y_scale(self):
        r = three_columns()
        panels = r["mpl_panels"]
        self.assertEqual(len(panels), 3)
        self.assertEqual([[short(line[0]) for line in p["lines"]] for p in panels],
                         [["A_fine", "A_coarse"], ["B_fine", "B_coarse"], ["C_fine", "C_coarse"]])
        self.assertEqual([p["title"] for p in panels], ["Sample A", "Sample B", "Sample $\\mathit{C}$"])
        self.assertEqual(panels[0]["ylim"], panels[1]["ylim"])
        self.assertEqual(panels[0]["ylim"], panels[2]["ylim"])
        self.assertTrue(panels[0]["ylabel"])
        self.assertEqual([p["ylabel"] for p in panels[1:]], ["", ""], "the y title on the first column only")
        self.assertTrue(all(p["xlabel"] == panels[0]["xlabel"] for p in panels), "the x title under every column")
        self.assertEqual([p["ytick_labels_shown"] for p in panels], [True, False, False])
        self.assertEqual([[short(t) for t in p["legend"]] for p in panels], [["A_fine", "A_coarse"], ["B_fine", "B_coarse"], ["C_fine", "C_coarse"]])
        # left to right, without overlapping, inside the figure, room above for the titles
        boxes = [p["box"] for p in panels]
        for left, right in zip(boxes, boxes[1:]):
            self.assertGreater(right[0], left[0] + left[2])
        self.assertLess(boxes[0][1] + boxes[0][3], 0.97)

    def test_values_are_not_changed_by_the_layout(self):
        one = harness.report(harness.run_app(six_reflectance_spectra(), dict(BASE)))
        three = three_columns()
        by_name = {line[0]: line[2] for p in three["mpl_panels"] for line in p["lines"]}
        for name, _color, y in [(line[0], line[1], line[2]) for line in one["mpl_panels"][0]["lines"]]:
            self.assertEqual(by_name[name], y, name)
        self.assertEqual(one["plotted_csv"].splitlines()[1:], three["plotted_csv"].splitlines()[1:])

    def test_stacking_starts_again_in_each_column(self):
        r = three_columns(stack=True, global_offset=1.0)
        lowest = {}
        for p in r["mpl_panels"]:
            ys = [np.nanmin(line[2]) for line in p["lines"]]
            lowest[p["title"]] = ys
        for ys in lowest.values():
            self.assertAlmostEqual(ys[0], 0.0, places=9, msg="each column starts at the bottom")
            self.assertGreater(ys[1], ys[0])

    def test_an_empty_column_is_drawn_empty(self):
        state = {**BASE, "panel_columns": 2}
        state.update({f"col_{i}": 1 for i in range(6)})
        r = harness.report(harness.run_app(six_reflectance_spectra(), state))
        self.assertEqual([len(p["lines"]) for p in r["mpl_panels"]], [6, 0])

    def test_fewer_columns_fold_spectra_into_the_last(self):
        state = {**BASE, "panel_columns": 2, "col_5": 4, "col_4": 3}
        r = harness.report(harness.run_app(six_reflectance_spectra(), state))
        self.assertEqual([short(line[0]) for line in r["mpl_panels"][1]["lines"]], ["C_fine", "C_coarse"])
        self.assertEqual(r["session"]["settings"]["col_5"], 2)

    def test_one_legend_outside_right_for_all_columns(self):
        r = three_columns(legend_loc="outside right")
        legends = [p["legend"] for p in r["mpl_panels"]]
        self.assertEqual(legends[:2], [[], []])
        self.assertEqual([short(t) for t in legends[2]], ["A_fine", "A_coarse", "B_fine", "B_coarse", "C_fine", "C_coarse"])
        box = r["legend_box"]
        self.assertIsNone(box, "fig.axes[0] has no legend: it is on the last column")

    def test_zoom_inset_and_guides_in_every_column(self):
        r = three_columns(show_zoom=True, zoom_range=(450.0, 600.0), marks_text="550 mark\n380-780 Vis")
        self.assertEqual([p["insets"] for p in r["mpl_panels"]], [1, 1, 1])

    def test_tauc_fits_in_columns(self):
        r = three_columns(y_mode="tauc", tauc_range=(2.4, 2.8), tauc_range_set=True)
        self.assertEqual(len(r["mpl_panels"]), 3)
        self.assertEqual(len(r["fits"]), 6)


class PaletteTests(unittest.TestCase):
    def test_a_palette_for_each_column_by_default(self):
        r = three_columns()
        colours = [[line[1] for line in p["lines"]] for p in r["mpl_panels"]]
        for column, palette in zip(colours, ("blues", "oranges", "greens")):
            self.assertEqual(column, palette_sequence(palette, 2, False, 0))

    def test_one_palette_for_all_columns(self):
        r = three_columns(palette_per_column=False, palette="blues")
        colours = [[line[1] for line in p["lines"]] for p in r["mpl_panels"]]
        self.assertEqual(colours[0], colours[1])
        self.assertEqual(colours[0], colours[2], "the same position, the same colour in every column")

    def test_columns_of_different_lengths_keep_the_same_depth(self):
        state = {**BASE, "panel_columns": 2, "col_0": 1, "col_1": 1, "col_2": 1, "col_3": 2, "col_4": 2, "col_5": 2}
        state["vis_5"] = False
        r = harness.report(harness.run_app(six_reflectance_spectra(), state))
        first, second = ([line[1] for line in p["lines"]] for p in r["mpl_panels"])
        self.assertEqual(first, palette_sequence("blues", 3, False, 0))
        self.assertEqual(second, palette_sequence("oranges", 3, False, 0)[:2])

    def test_groups_take_precedence(self):
        r = three_columns(palette_group_size=2)
        colours = [line[1] for p in r["mpl_panels"] for line in p["lines"]]
        self.assertEqual(colours, grouped_colors(6, 2, list(GROUP_HUES), False, 0), "groups of two in display order, one hue each")


class PreviewTests(unittest.TestCase):
    def test_preview_has_the_same_columns_and_one_legend(self):
        r = three_columns()
        lines = [t for t in r["preview_traces"] if t[5] == "lines"]
        self.assertEqual([t[2] for t in lines], ["x", "x", "x2", "x2", "x3", "x3"])
        layout = r["preview_layout"]
        titles = [a["text"] for a in layout["annotations"]]
        self.assertEqual(titles[:3], ["Sample A", "Sample B", "Sample <i>C</i>"])
        self.assertEqual(layout["yaxis2"]["matches"], "y")
        self.assertFalse(layout["yaxis2"]["showticklabels"])
        self.assertTrue(layout["yaxis"]["title"]["text"])

    def test_a_name_repeated_in_several_columns_is_listed_once(self):
        state = {**BASE, "panel_columns": 2, "col_0": 1, "col_1": 2, "_val_lbl_0": "same", "_val_lbl_1": "same",
                 "palette_per_column": False, "sp_color_0": "#123456", "sp_color_1": "#123456"}
        r = harness.report(harness.run_app(six_reflectance_spectra(), state))
        same = [t for t in r["preview_traces"] if t[0] == "same" and t[5] == "lines"]
        self.assertEqual([t[3] for t in same], [True, False])


class SidebarTests(unittest.TestCase):
    def test_spread_titles_save_and_reopen(self):
        at = harness.run_app(six_reflectance_spectra(), {**BASE, "panel_columns": 3})
        button = [b for b in at.button if b.label.startswith("表示順で列")]
        self.assertEqual(len(button), 1)
        button[0].click().run()
        r = harness.report(at)
        self.assertEqual([r["session"]["settings"][f"col_{i}"] for i in range(6)], [1, 1, 2, 2, 3, 3])
        self.assertEqual([len(p["lines"]) for p in r["mpl_panels"]], [2, 2, 2])
        at.text_input(key="panel_title_2").input("24 h").run()
        raw = json.dumps(harness.report(at)["session"]).encode("utf-8")
        reopened = harness.report(harness.run_app({}, {"_test_restore": raw}))
        self.assertEqual([p["title"] for p in reopened["mpl_panels"]], ["", "24 h", ""])
        self.assertEqual([len(p["lines"]) for p in reopened["mpl_panels"]], [2, 2, 2])
        self.assertEqual(decode_project(raw)["settings"]["panel_columns"], 3)

    def test_picking_a_column_moves_the_spectrum_and_recolours(self):
        at = harness.run_app(six_reflectance_spectra(), {**BASE, "panel_columns": 2})
        at.radio(key="col_0").set_value(2).run()
        r = harness.report(at)
        self.assertEqual([short(line[0]) for line in r["mpl_panels"][1]["lines"]], ["A_fine"])
        self.assertEqual(r["mpl_panels"][1]["lines"][0][1], palette_sequence("oranges", 5, False, 0)[0])

    def test_back_to_one_column_keeps_the_choices(self):
        at = harness.run_app(six_reflectance_spectra(), {**BASE, "panel_columns": 3, "col_4": 3, "col_5": 3})
        at.selectbox(key="panel_columns").set_value(1).run()
        r = harness.report(at)
        self.assertEqual(len(r["mpl_panels"]), 1)
        self.assertEqual(r["session"]["settings"]["col_5"], 3)


if __name__ == "__main__":
    unittest.main()
