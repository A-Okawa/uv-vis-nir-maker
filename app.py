import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import OrderedDict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import hashlib
import html
import inspect
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from project_io import (
    GLOBAL_KEYS, PATTERN_KEY, MAX_PANEL_COLUMNS, X_LIMITS, ENERGY_LIMITS, X_UNITS, Y_MODES, INPUT_Y_MODES, NORMALIZE_MODES,
    TAUC_TRANSITIONS, LEGEND_LOCATIONS, LINE_STYLES, ProjectError, encode_project, decode_project,
    atomic_save, project_fingerprint, clean_settings,
)
from uvvis_io import read_spectra, UvVisParseError, SUPPORTED_EXTENSIONS, condition_summary
from uvvis_processing import (
    EV_NM, X_UNIT_LABELS, X_UNIT_TEXT, Y_MODE_LABELS, TAUC_LABELS, x_from_nm, range_in_unit, convert_y,
    tauc_transform, smooth, detect_peaks, optical_indices, WEIGHTED_BANDS, AVERAGE_WEIGHTS,
    invalid_for_conversion, normalization_affine, line_fit, range_dependence, baseline_intersection,
)
import uvvis_qc as QC
from figure_style import (
    STYLE_DEFAULTS, STYLE_KEYS, FIGURE_PRESETS_MM, FONT_FAMILIES, METRIC_COMPATIBLE, mm_to_inches, inches_to_mm,
    font_rcparams, apply_mpl_style, export_figure, resolve_font, css_font_stack, validate_style_settings,
)
from palettes import (
    PALETTES, PALETTE_NAMES, DEFAULT_PALETTE, REFERENCE_COLORS, MAX_SHADE_STEPS,
    palette_sequence, swatch_colors, load_colors, color_emoji, grouped_colors, is_shade_palette, GROUP_HUES,
)
from rich_text import rich, to_html, plain
from style_templates import encode_style_template, decode_style_template
from plot_extras import (
    PreparedCurve, parse_marks, add_mpl_marks, add_plotly_marks, add_mpl_bands, add_plotly_bands,
    add_mpl_zoom_inset, add_plotly_zoom_inset, top_labels_height,
)

APP_VERSION = "1.3.3"
LAST_UPDATED = "2026-12-07"
LOCAL_MODE = os.environ.get("UVVIS_MAKER_LOCAL") == "1"
# Named colours in the graph app's format; copy that app's colors.csv here to share its names.
COLORS_FILE = Path(__file__).resolve().parent / "colors.csv"
LOCAL_DATA_DIR = (Path(os.environ["UVVIS_MAKER_DATA_DIR"]).expanduser()
                  if LOCAL_MODE and os.environ.get("UVVIS_MAKER_DATA_DIR") else None)
LANGUAGES = {"日本語": "ja", "English": "en"}
# Tick intervals that suit each axis unit (major, minor).
UNIT_TICKS = {"nm": (200.0, 100.0), "um": (0.5, 0.1), "eV": (0.5, 0.1), "cm-1": (5000.0, 1000.0)}
PLOTLY_DASH = {"solid": "solid", "dashed": "dash", "dotted": "dot", "dashdot": "dashdot"}
MPL_LINESTYLE = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}
BAND_PRESET = "300-380 UV\n380-780 Vis\n780-2500 NIR"
# Default palette of each column of panels, left to right (as in XRD Maker): blue, vermilion, green, grey shades.
COLUMN_PALETTES = ("blues", "oranges", "greens", "greys")
# The graph app's look (the "figapp" preset) is also how a new project starts, as in Raman Maker:
# Arial 7 pt labels, 6.5 pt ticks and legend, 0.5 pt axes, 0.9 pt lines, 2.5 pt outward ticks; in this app the
# top and right frame is drawn by default (it can be turned off under the figure settings).
FIGAPP_STYLE = dict(font_family="Arial", font_size=7.0, tick_font_size=6.5, legend_font_size=6.5,
                    label_fontsize=7, annotation_font_size=6, marks_fontsize=6,
                    line_width=0.9, reference_line_width=0.6, axes_line_width=0.5, tick_length=2.5, tick_direction="out",
                    axes_box=True, margin_left=.15, margin_right=.965, margin_bottom=.14, margin_top=.97)

# ===== 翻訳辞書 / Translation dictionary =====
TRANSLATIONS = {
    "ja": {
        "password_prompt": "パスワードを入力してください",
        "login": "ログイン",
        "wrong_password": "パスワードが違います",
        "app_caption": "複数スペクトル重ね合わせ・%T / Abs / %R / F(R) / Tauc 変換・T_lum / T_sol・論文用 PDF / SVG / TIFF 出力",
        "label": "ラベル",
        "add_italic": "＋斜体",
        "italic_help": "末尾に `<i>TEXT</i>` を追加。TEXT を書き換えて使用。文字を選んで Ctrl+I（Mac は ⌘+I）でも斜体",
        "add_subscript": "＋x₂",
        "subscript_help": "下付き：末尾に `_{N}` を追加。N を書き換えて使用。文字を選んで Ctrl+,（カンマ）でも下付き",
        "add_superscript": "＋x²",
        "superscript_help": "上付き：末尾に `^{N}` を追加。N を書き換えて使用。文字を選んで Ctrl+.（ピリオド）でも上付き",
        "change_color": "🎨 色を変更",
        "session_header": "💾 セッション",
        "load_session": "保存した作業を開く (.json)",
        "project_help": "測定データ、表示順、色、ラベル、変換、図の設定をまとめて保存・再開できます。",
        "project_loaded": "保存した作業を読み込みました。",
        "project_error": "作業ファイルを開けませんでした: ",
        "new_project": "新しい作業を始める",
        "resume_local": "前回の自動保存から再開",
        "autosaved": "PCに自動保存済み · {time}",
        "autosave_error": "自動保存できませんでした。作業ファイルをダウンロードして保存してください: ",
        "local_mode": "PC版 · データと自動保存はこのPC内に保存されます。",
        "data_header": "📂 UV-Vis-NIR データ",
        "data_upload": "スペクトル（JASCO・Shimadzu・Cary・Hitachi・PerkinElmer のテキスト/CSV、JCAMP-DX、xlsx）",
        "native_help": "装置ソフトのテキスト/CSV 出力をそのまま読み込めます。1 ファイルに複数のスペクトル（複数列・複数ブロック）があれば別々に表示します。",
        "read_error": "測定データを読み込めませんでした: ",
        "duplicate_names": "同名のファイルがあります。ファイル名を変更して選び直してください（現在の作業は保持しています）: ",
        "project_save_error": "作業ファイルを保存できません。データ量やラベルを確認してください: ",
        "scan_count": "{files} ファイル · {scans} スペクトル",
        "data_range": "測定データの全範囲を表示",
        "download_desktop": "PC用をダウンロード (.zip)",
        "desktop_help": "Mac・Windows対応。初回セットアップ後はオフラインで使用できます。",
        "restored": "復元済み: ",
        "graph_settings": "⚙️ グラフ設定",
        "xrange": "波長範囲 (nm)",
        "show_legend_cb": "凡例を表示",
        "tick_settings": "目盛り設定",
        "major_tick": "横軸 主目盛り間隔",
        "show_minor_cb": "副目盛りを表示",
        "minor_tick": "横軸 副目盛り間隔",
        "sample_labels": "サンプルラベル（グラフ内）",
        "show_side_labels_cb": "グラフ内にラベルを表示",
        "label_pos": "ラベル位置",
        "left": "左",
        "right": "右",
        "label_fontsize": "ラベル文字サイズ",
        "label_offset_x": "横オフセット（軸幅の %）",
        "label_offset_x_help": "正=グラフ内側、負=グラフ外側",
        "label_offset_y": "縦オフセット（曲線高さ比）",
        "label_offset_y_help": "0=曲線の最小値、1.0=最大値付近",
        "fig_size": "📐 図サイズ・出力",
        "save_session": "💾 作業を保存・ダウンロード (.json)",
        "show_panel": "⚙️ スペクトル設定パネルを表示",
        "spectra_md": "#### スペクトル",
        "display_order": "表示順",
        "show_cb": "表示する",
        "line_style": "線種",
        "offset_adj": "オフセット調整",
        "y_position": "Y位置（絶対値）",
        "scale": "倍率",
        "drag_zoom": "ドラッグで範囲ズーム ／ ダブルクリックでリセット",
        "interactive_preview": "インタラクティブ",
        "export_preview": "保存画像のプレビュー",
        "export_preview_caption": "図サイズ: {width:.1f} × {height:.1f} mm · PNG / TIFF: {dpi} DPI（プレビューは150 DPI）",
        "save_tiff": "📥 TIFF として保存 ({dpi} DPI)",
        "save_png": "📥 PNG として保存 ({dpi} DPI)",
        "upload_prompt": "スペクトルのファイルを選択するか、保存した作業ファイル（.json）を開いてください。",
    },
    "en": {
        "password_prompt": "Enter password",
        "login": "Login",
        "wrong_password": "Incorrect password",
        "app_caption": "Multi-spectrum overlay · %T / Abs / %R / F(R) / Tauc conversion · T_lum / T_sol · Publication-quality PDF / SVG / TIFF export",
        "label": "Label",
        "add_italic": "+Italic",
        "italic_help": "Appends `<i>TEXT</i>`; replace TEXT. Or select text and press Ctrl+I (⌘+I on a Mac).",
        "add_subscript": "+x₂",
        "subscript_help": "Subscript: appends `_{N}`; replace N. Or select text and press Ctrl+, (comma).",
        "add_superscript": "+x²",
        "superscript_help": "Superscript: appends `^{N}`; replace N. Or select text and press Ctrl+. (period).",
        "change_color": "🎨 Change color",
        "session_header": "💾 Session",
        "load_session": "Open saved project (.json)",
        "project_help": "Save and reopen measurements, order, colors, labels, conversions and figure settings together.",
        "project_loaded": "Project restored.",
        "project_error": "Could not open the project: ",
        "new_project": "Start a new project",
        "resume_local": "Resume the previous autosave",
        "autosaved": "Autosaved on this PC · {time}",
        "autosave_error": "Could not autosave. Download the project to keep your work: ",
        "local_mode": "PC edition · Data and autosaves stay on this computer.",
        "data_header": "📂 UV-Vis-NIR Data",
        "data_upload": "Spectra (JASCO, Shimadzu, Cary, Hitachi, PerkinElmer text/CSV, JCAMP-DX, xlsx)",
        "native_help": "Instrument text/CSV exports are read as they are. Several spectra in one file (columns or blocks) are shown separately.",
        "read_error": "Could not read measurement data: ",
        "duplicate_names": "Files have duplicate names. Rename them and select again; your current work is kept: ",
        "project_save_error": "Could not save the project. Check the data size and labels: ",
        "scan_count": "{files} files · {scans} spectra",
        "data_range": "Show the full measured range",
        "download_desktop": "Download PC edition (.zip)",
        "desktop_help": "For Mac and Windows. Works offline after the first setup.",
        "restored": "Restored: ",
        "graph_settings": "⚙️ Graph Settings",
        "xrange": "Wavelength range (nm)",
        "show_legend_cb": "Show legend",
        "tick_settings": "Tick settings",
        "major_tick": "x major tick interval",
        "show_minor_cb": "Show minor ticks",
        "minor_tick": "x minor tick interval",
        "sample_labels": "Sample labels (in plot)",
        "show_side_labels_cb": "Show labels in plot",
        "label_pos": "Label position",
        "left": "Left",
        "right": "Right",
        "label_fontsize": "Label font size",
        "label_offset_x": "Horizontal offset (% of axis width)",
        "label_offset_x_help": "Positive=inside, Negative=outside",
        "label_offset_y": "Vertical offset (curve height ratio)",
        "label_offset_y_help": "0=minimum of the curve, 1.0=near its maximum",
        "fig_size": "📐 Figure Size & Export",
        "save_session": "💾 Save and download project (.json)",
        "show_panel": "⚙️ Show spectrum settings panel",
        "spectra_md": "#### Spectra",
        "display_order": "Display order",
        "show_cb": "Show",
        "line_style": "Line style",
        "offset_adj": "Offset adjustment",
        "y_position": "Y position (absolute)",
        "scale": "Scale factor",
        "drag_zoom": "Drag to zoom / Double-click to reset",
        "interactive_preview": "Interactive",
        "export_preview": "Export preview",
        "export_preview_caption": "Figure size: {width:.1f} × {height:.1f} mm · PNG / TIFF: {dpi} DPI (preview: 150 DPI)",
        "save_tiff": "📥 Save as TIFF ({dpi} DPI)",
        "save_png": "📥 Save as PNG ({dpi} DPI)",
        "upload_prompt": "Choose spectrum files or open a saved project (.json) to continue.",
    },
}

st.set_page_config(page_title="UV-Vis-NIR Maker", page_icon="🌈", layout="wide")
# Full-width preview image on old and new Streamlit (use_column_width now shows a warning box).
_IMAGE_PARAMETERS = inspect.signature(st.image).parameters
FULL_WIDTH_IMAGE = ({"width": "stretch"} if "int" not in str(_IMAGE_PARAMETERS["width"].annotation)
                    else {"use_container_width": True} if "use_container_width" in _IMAGE_PARAMETERS
                    else {"use_column_width": True})


def _full_width(widget):
    """Stretch a widget to its column: width="stretch" where Streamlit has the new width argument
    (use_container_width is deprecated there and is to be removed), use_container_width on 1.32."""
    width = inspect.signature(widget).parameters.get("width")
    return {"width": "stretch"} if width is not None and isinstance(width.default, str) else {"use_container_width": True}


FULL_WIDTH = {name: _full_width(getattr(st, name)) for name in ("button", "download_button", "popover", "plotly_chart")}

# ===== 言語選択 / Language selection =====
_lang_option = st.sidebar.radio(
    "🌐 Language / 言語", list(LANGUAGES),
    horizontal=True, key="lang_radio",
)
_lang_code = LANGUAGES.get(_lang_option, "ja")
T = {**TRANSLATIONS["en"], **TRANSLATIONS[_lang_code]}


def ui(ja, en):
    """Inline screen text in Japanese or English."""
    return ja if _lang_code == "ja" else en


def _widget_default(key, default, checkbox=False, number=False):
    # A restored value has one owner: session state. Passing a second widget
    # default causes Streamlit's duplicate-default warning after project loads.
    if st.session_state.get(key) is None:
        st.session_state[key] = default
    return False if checkbox else "min" if number else None


# ===== パスワード認証 =====
def check_password():
    if LOCAL_MODE:
        return True
    if st.session_state.get("authenticated"):
        return True
    pwd = st.secrets.get("password", "")
    st.title("🌈 UV-Vis-NIR Maker")
    entered = st.text_input(T["password_prompt"], type="password")
    if st.button(T["login"]):
        if entered == pwd:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error(T["wrong_password"])
    return False


if not check_password():
    st.stop()

st.title("UV-Vis-NIR Maker")
st.caption(T["app_caption"])
if LOCAL_MODE:
    st.caption(T["local_mode"])


# ===== LoadedSpectrum =====
class LoadedSpectrum:
    """One spectrum of a stored file (a file can hold several)."""
    def __init__(self, name: str, source: str, spectrum):
        self.name = name
        self.source = source
        self.spectrum = spectrum


def mpl_to_plotly(text: str) -> str:
    r"""Label markup (<i>…</i>, _{…}, ^{…}, and $\it{x}$ mathtext) → Plotly HTML."""
    return to_html(text)


# ===== ラベル入力（書式ボタン付き） =====
def label_input(key: str, default: str = "") -> str:
    val_key = f"_val_{key}"
    ver_key = f"_ver_{key}"

    if val_key not in st.session_state:
        st.session_state[val_key] = default
    if ver_key not in st.session_state:
        st.session_state[ver_key] = 0

    inp_key = f"_inp_{key}_v{st.session_state[ver_key]}"
    if inp_key not in st.session_state:
        st.session_state[inp_key] = st.session_state[val_key]
    inp = st.text_input(T["label"], key=inp_key)
    st.session_state[val_key] = inp

    c1, c2, c3 = st.columns(3)
    if c1.button(T["add_italic"], key=f"_bi_{key}", **FULL_WIDTH["button"], help=T["italic_help"]):
        st.session_state[val_key] = inp + "<i>TEXT</i>"
        st.session_state[ver_key] += 1
        st.rerun()
    if c2.button(T["add_subscript"], key=f"_bs_{key}", **FULL_WIDTH["button"], help=T["subscript_help"]):
        st.session_state[val_key] = inp + "_{N}"
        st.session_state[ver_key] += 1
        st.rerun()
    if c3.button(T["add_superscript"], key=f"_bp_{key}", **FULL_WIDTH["button"], help=T["superscript_help"]):
        st.session_state[val_key] = inp + "^{N}"
        st.session_state[ver_key] += 1
        st.rerun()
    return st.session_state[val_key]


# ===== 色（グラフ描画appと同じ色の組み合わせ） =====
OTHER_COLOR = "—"
SWATCH_SETS = OrderedDict([(name, None) for name in PALETTES])


def swatch_set_label(key):
    return PALETTE_NAMES[_lang_code][key]


def named_colors():
    return load_colors(COLORS_FILE)


def _int_or(value, default):
    return value if type(value) is int else default


def spectrum_display_order():
    """Spectrum indices in display order (the 表示順 numbers; equal numbers keep the file order)."""
    state = st.session_state
    n = len(state.get("_spectrum_names") or [])
    return sorted(range(n), key=lambda i: (_int_or(state.get(f"ord_{i}"), i + 1), i))


def palette_range(n):
    """First and last display positions (1-based, inclusive) that take the palette; the rest are the base colour.

    palette_to = 0 means "to the last spectrum", so spectra added later are included.
    """
    state = st.session_state
    lo = min(max(_int_or(state.get("palette_from"), 1), 1), max(n, 1))
    to = _int_or(state.get("palette_to"), 0)
    hi = n if to <= 0 else min(max(to, lo), n)
    return lo, hi


def palette_base_color():
    value = st.session_state.get("palette_base_color")
    return value if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) else "#000000"


def palette_items():
    """Colour keys in display order: [(key, visible)]."""
    state = st.session_state
    return [(f"sp_color_{i}", state.get(f"vis_{i}", True) is not False) for i in spectrum_display_order()]


def palette_plan():
    """The palette colour for every spectrum key, and the number of spectra it colours.

    Visible spectra within the chosen range take the palette in display order (shades spread over
    them, as the graph app spreads them over its series); hidden ones continue after them. Spectra
    outside the range (a substrate or a reference, for example) take the base colour, black by default.
    """
    state = st.session_state
    name = state.get("palette", DEFAULT_PALETTE)
    name = name if name in PALETTES else DEFAULT_PALETTE
    reverse, steps = bool(state.get("palette_reverse", False)), _int_or(state.get("palette_steps"), 0)
    items = palette_items()
    lo, hi = palette_range(len(items))
    shaded = items[lo - 1:hi]
    group_size = palette_group_size()
    if group_size:
        # Groups of spectra in display order (three sieve fractions of one sample, say): one hue per
        # group, the same shades within each. Hidden spectra keep their place, so the groups stay put.
        plan = {key: palette_base_color() for key, _ in items[:lo - 1] + items[hi:]}
        plan.update(zip([key for key, _ in shaded], grouped_colors(len(shaded), group_size, palette_group_hues(), reverse, steps)))
        return plan, group_size
    if panel_count() > 1:
        return _panel_palette_plan(name, reverse, steps)
    visible = [key for key, shown in shaded if shown]
    hidden = [key for key, shown in shaded if not shown]
    plan = {key: palette_base_color() for key, _ in items[:lo - 1] + items[hi:]}
    plan.update(zip(visible, palette_sequence(name, len(visible), reverse, steps)))
    plan.update(zip(hidden, palette_sequence(name, len(shaded), reverse, steps)[len(visible):]))
    return plan, len(visible)


# ===== 列（パネル）：各列がそれぞれのスペクトルの重ね描き（XRD Maker と同じ） =====
def panel_count():
    """Number of columns of panels (1 = the usual single figure)."""
    return min(max(_int_or(st.session_state.get("panel_columns"), 1), 1), MAX_PANEL_COLUMNS)


def spectrum_panel(i, n=None):
    """Column (0-based) of spectrum i; a column beyond the current count falls into the last one."""
    n = panel_count() if n is None else n
    return min(max(_int_or(st.session_state.get(f"col_{i}"), 1), 1), n) - 1


def panel_groups(order):
    """The given spectrum indices split into the columns, each keeping the given order."""
    n = panel_count()
    return [[i for i in order if spectrum_panel(i, n) == c] for c in range(n)]


def panel_titles():
    return [str(st.session_state.get(f"panel_title_{c + 1}") or "") for c in range(panel_count())]


def panel_gap_inches(tick_pt):
    """Space between two columns: room for the tick labels that meet there ("2500" and "300")."""
    return 2.2 * float(tick_pt) / 72


def panel_wspace(n, width_in, left, right, tick_pt):
    """That space as a fraction of a column's width (matplotlib's wspace)."""
    gap = panel_gap_inches(tick_pt)
    column = max((width_in * (right - left) - (n - 1) * gap) / n, 0.1)
    return gap / column


def _spread_columns():
    """Assign the spectra to the columns in display order, the same number to each (9 in 3 columns: 3 each)."""
    order, n = spectrum_display_order(), panel_count()
    for rank, i in enumerate(order):
        st.session_state[f"col_{i}"] = rank * n // max(len(order), 1) + 1
    _apply_palette()


def column_palette(c, name):
    """Palette of column c (0-based): its own when "a palette for each column" is on, else the main one (name)."""
    state = st.session_state
    if not state.get("palette_per_column", True):
        return name
    own = state.get(f"palette_col_{c + 1}", COLUMN_PALETTES[c % len(COLUMN_PALETTES)])
    return own if own in PALETTES else name


def _panel_palette_plan(name, reverse, steps):
    """With several columns the palette goes by position within each column: the k-th visible spectrum of
    every column takes the k-th colour of its column's palette (the same depth in every column). The range
    (palette_from/to) counts positions within a column."""
    state = st.session_state
    groups = [[(f"sp_color_{i}", state.get(f"vis_{i}", True) is not False) for i in column]
              for column in panel_groups(spectrum_display_order())]
    plan, shaded = {}, []
    for group in groups:
        lo, hi = palette_range(len(group))
        plan.update({key: palette_base_color() for key, _ in group[:lo - 1] + group[hi:]})
        shaded.append(group[lo - 1:hi])
    width = max((sum(1 for _, shown in group if shown) for group in shaded), default=0)
    for c, group in enumerate(shaded):
        own = column_palette(c, name)
        visible = [key for key, shown in group if shown]
        hidden = [key for key, shown in group if not shown]
        plan.update(zip(visible, palette_sequence(own, width, reverse, steps)))
        plan.update(zip(hidden, palette_sequence(own, width + len(hidden), reverse, steps)[width:]))
    return plan, width


def palette_group_size():
    """Spectra per colour group (0: no groups, one palette over all spectra)."""
    return min(max(_int_or(st.session_state.get("palette_group_size"), 0), 0), MAX_SHADE_STEPS)


def palette_group_hues():
    value = st.session_state.get("palette_group_hues")
    hues = [h for h in value if is_shade_palette(h)] if isinstance(value, (list, tuple)) else []
    return hues or list(GROUP_HUES)


def _apply_palette():
    """Colour the visible spectra: the palette within the range, the base colour outside."""
    plan, _ = palette_plan()
    grouped = bool(palette_group_size())
    for key, shown in palette_items():
        if shown or grouped:
            st.session_state[key] = plan[key]
    for key in list(st.session_state):
        if str(key).startswith(("_palview_", "_cname_")):
            del st.session_state[key]


def _set_palette_range(n):
    lo, hi = st.session_state.get("_palette_range", (1, n))
    st.session_state["palette_from"] = int(lo)
    st.session_state["palette_to"] = 0 if int(hi) >= n else int(hi)
    _apply_palette()


def top_to_bottom(levels):
    """Positions ordered as the curves appear from top to bottom, for the legend.

    ``levels`` are the curves' vertical positions (stacking offsets) in display order;
    equal levels (overlaid curves) keep the display order.
    """
    return sorted(range(len(levels)), key=lambda k: -levels[k])


def _set_color(key, value):
    st.session_state[key] = value


def _named_color_chosen(key, name_key):
    value = named_colors().get(st.session_state.get(name_key))
    if value:
        st.session_state[key] = value


def swatch_set_colors(set_key, n_items):
    return swatch_colors(set_key, n_items, bool(st.session_state.get("palette_reverse", False)),
                         _int_or(st.session_state.get("palette_steps"), 0))


# ===== カラーポップアップ =====
def color_picker_popover(key: str, default_hex: str, n_items: int = 1):
    """Colour of one spectrum: swatches of the graph app's palettes, colours by name, or any colour."""
    _widget_default(key, default_hex)
    current = str(st.session_state[key])

    st.markdown(
        f'<div style="background:{current};height:20px;border-radius:5px;'
        f'border:1px solid #ccc;margin-bottom:4px"></div>',
        unsafe_allow_html=True,
    )
    with st.popover(T["change_color"], **FULL_WIDTH["popover"]):
        view_key = f"_palview_{key}"
        if st.session_state.get(view_key) not in SWATCH_SETS:
            st.session_state[view_key] = st.session_state.get("palette", DEFAULT_PALETTE)
        st.selectbox(ui("色の組み合わせ", "Palette"), list(SWATCH_SETS), key=view_key,
                     format_func=swatch_set_label,
                     help=ui("グラフ描画appと同じ組み合わせです。濃淡は、色を付けるスペクトルの数（または「濃淡の段数」）で分けた色で、"
                             "一番薄い色でも白地とのコントラストが 3:1 以上です。",
                             "The graph app's palettes. Shades are split by the number of coloured spectra "
                             "(or the shade steps); even the lightest has at least 3:1 contrast against white."))
        colors = swatch_set_colors(st.session_state[view_key], n_items)
        cols = st.columns(len(colors))
        for j, hex_c in enumerate(colors):
            with cols[j]:
                selected = hex_c.lower() == current.lower()
                st.markdown(
                    f'<div style="background:{hex_c};height:24px;border-radius:3px;'
                    f'border:{"3px solid #333" if selected else "1px solid #ccc"};'
                    f'margin-bottom:2px"></div>',
                    unsafe_allow_html=True,
                )
                st.button("✓" if selected else " ", key=f"{key}_sw_{j}", help=hex_c.upper(),
                          **FULL_WIDTH["button"], on_click=_set_color, args=(key, hex_c))
        names = named_colors()
        name_key = f"_cname_{key}"
        st.session_state[name_key] = next((n for n, h in names.items() if h.lower() == current.lower()), OTHER_COLOR)
        st.selectbox(ui("名前で選ぶ", "By name"), [OTHER_COLOR] + list(names), key=name_key,
                     on_change=_named_color_chosen, args=(key, name_key),
                     format_func=lambda n: n if n == OTHER_COLOR else f"{color_emoji(names[n])} {n}  {names[n]}",
                     help=ui("colors.csv の色（グラフ描画appと同じ書式「名前,#RRGGBB」）。グラフ描画appの colors.csv をこのアプリのフォルダに置くと、同じ名前の色を選べます。",
                             "Colours from colors.csv (the graph app's format, name,#RRGGBB). Put the graph app's colors.csv in this app's folder to share its names."))
        st.color_picker(ui("自由に選ぶ", "Any colour"), key=key)
    return st.session_state[key]


# ===== セッション保存/復元 =====
# Keep conditional widget values when their controls are temporarily hidden.
for _key in list(st.session_state):
    if _key != "lang_radio" and (_key in GLOBAL_KEYS or PATTERN_KEY.fullmatch(_key)):
        st.session_state[_key] = st.session_state[_key]


def provenance() -> dict:
    """The app and library versions, recorded in projects and analysis reports."""
    import matplotlib as _mpl
    import scipy as _scipy
    import plotly as _plotly
    return {"name": "UV-Vis-NIR Maker", "version": APP_VERSION, "last_updated": LAST_UPDATED,
            "python": platform.python_version(), "platform": sys.platform,
            "libraries": {"numpy": np.__version__, "scipy": _scipy.__version__, "matplotlib": _mpl.__version__,
                          "pandas": pd.__version__, "plotly": _plotly.__version__, "streamlit": st.__version__}}


def build_session_json() -> bytes:
    settings = {key: value for key, value in st.session_state.items()
                if key in GLOBAL_KEYS or PATTERN_KEY.fullmatch(key)}
    return encode_project(st.session_state.get("_spectra_bytes", {}), settings, provenance())


def restore_session(json_bytes: bytes):
    # This function is called only from callbacks, before widgets are created.
    project = decode_project(json_bytes)
    for key in list(st.session_state):
        # The screen language is the person's own choice: opening someone's project keeps it.
        if key != "lang_radio" and (key in GLOBAL_KEYS or PATTERN_KEY.fullmatch(key)
                                    or re.fullmatch(r"_(?:inp|ver)_lbl_.*|_(?:palview|cname)_.*|_auto_labels|_size_signature", key)):
            del st.session_state[key]
    st.session_state["_spectra_bytes"] = project["spectra_files"]
    st.session_state.pop("_upload_error", None)
    st.session_state.update({key: value for key, value in project["settings"].items() if key != "lang_radio"})
    st.session_state["_file_epoch"] = st.session_state.get("_file_epoch", 0) + 1
    st.session_state["_spectrum_names"] = None
    st.session_state["_project_loaded"] = True
    st.session_state.pop("_project_error", None)
    st.session_state.pop("_autosave_fingerprint", None)


def _open_uploaded_project():
    upload = st.session_state.get("_session_upload")
    if upload is not None:
        try:
            restore_session(upload.getvalue())
        except (ProjectError, ValueError) as exc:
            st.session_state["_project_error"] = str(exc)


def _open_local_autosave():
    try:
        restore_session((LOCAL_DATA_DIR / "autosave.json").read_bytes())
    except (OSError, ProjectError) as exc:
        st.session_state["_project_error"] = str(exc)


def _open_style_template(raw: bytes | None = None):
    """Apply a style template: the uploaded file, or ``raw`` bytes given directly."""
    if raw is None:
        upload = st.session_state.get("_style_upload")
        if upload is None:
            return
        raw = upload.getvalue()
    try:
        settings = decode_style_template(raw)
        clean_settings({**{key: st.session_state[key] for key in STYLE_KEYS if key in st.session_state}, **settings})
        st.session_state.update(settings)
        st.session_state.pop("_size_signature", None)
        st.session_state.pop("_auto_labels", None)
        st.session_state["_style_loaded"] = True
        st.session_state.pop("_style_error", None)
    except (ProjectError, ValueError) as exc:
        st.session_state["_style_error"] = str(exc)


def _apply_figure_preset():
    name = st.session_state["figure_preset"]
    preset = FIGURE_PRESETS_MM.get(name)
    if preset:
        st.session_state["fig_width"], st.session_state["fig_height"] = map(mm_to_inches, preset)
        if name == "figapp":
            st.session_state.update(FIGAPP_STYLE)
        else:
            compact = name == "single"
            size = 9.0 if compact else 11.0
            st.session_state.update(font_size=size, tick_font_size=size, legend_font_size=size,
                label_fontsize=8 if compact else 10, annotation_font_size=6 if compact else 7, marks_fontsize=6 if compact else 7,
                margin_left=.18 if compact else .13, margin_bottom=.22 if compact else .15)
    st.session_state.pop("_size_signature", None)


def _update_figure_dimension(axis):
    value = st.session_state[f"_figure_{axis}"]
    st.session_state[f"fig_{axis}"] = mm_to_inches(value) if st.session_state["size_unit"] == "mm" else value
    st.session_state["figure_preset"] = "custom"


def _update_margin(key):
    value = st.session_state[f"_percent_{key}"] / 100
    st.session_state[key] = 1 - value if key in ("margin_right", "margin_top") else value


def _new_project():
    for key in list(st.session_state):
        if ((key in GLOBAL_KEYS and key != "lang_radio") or PATTERN_KEY.fullmatch(key)
                or re.fullmatch(r"_(?:inp|ver)_lbl_.*|_(?:palview|cname)_.*|_auto_labels|_size_signature", key)):
            del st.session_state[key]
    st.session_state["_spectra_bytes"] = {}
    st.session_state.pop("_upload_error", None)
    st.session_state["_file_epoch"] = st.session_state.get("_file_epoch", 0) + 1
    st.session_state["_spectrum_names"] = None
    st.session_state.pop("_project_loaded", None)
    st.session_state.pop("_project_error", None)


def _uploaded_files_changed(widget_key):
    files = st.session_state.get(widget_key) or []
    names = [file.name for file in files]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        st.session_state["_upload_error"] = ", ".join(duplicates)
        return
    st.session_state.pop("_upload_error", None)
    # Comparing the spectrum identities happens later, before their widgets.
    st.session_state["_spectra_bytes"] = {file.name: file.getvalue() for file in files}


SPECTRUM_KEY_TEMPLATES = ["vis_{}", "ord_{}", "_val_lbl_{}", "_ver_lbl_{}", "sp_color_{}", "ls_{}", "extra_offset_{}", "yoff_{}", "scale_{}", "ymode_{}", "col_{}"]


def _remap_file_session_state(old_names: list, new_names: list, key_tmpls: list):
    """ファイルセットが変更された時、位置インデックスベースのキーを名前基準で再マップする。"""
    old_vals: dict[str, dict] = {}
    for old_i, name in enumerate(old_names):
        old_vals[name] = {tmpl: st.session_state.get(tmpl.format(old_i)) for tmpl in key_tmpls}
    for old_i in range(len(old_names)):
        for tmpl in key_tmpls:
            st.session_state.pop(tmpl.format(old_i), None)
    for new_i, name in enumerate(new_names):
        if name in old_vals:
            for tmpl, val in old_vals[name].items():
                if val is None:
                    continue
                new_k = tmpl.format(new_i)
                st.session_state[new_k] = val + 1 if tmpl.startswith("_ver_") else val


def _update_yrange():
    """The manual y range from its two inputs (kept as the saved pair only while the minimum is below the maximum)."""
    low, high = float(st.session_state["_yrange_lo"]), float(st.session_state["_yrange_hi"])
    if low < high:
        st.session_state["yrange"] = (low, high)
        st.session_state["_yrange_signature"] = (low, high)


def _add_band_preset():
    """Append the UV / Vis / NIR bands to the marks (once); runs before the text area is drawn."""
    existing = st.session_state.get("marks_text", "") or ""
    if BAND_PRESET not in existing:
        st.session_state["marks_text"] = (existing.rstrip("\n") + "\n" + BAND_PRESET).lstrip("\n")


def _axis_unit_ticks(unit):
    """Tick intervals and peak-label decimals that suit an axis unit (nm → eV …); the nm range stays."""
    major, minor = UNIT_TICKS[unit]
    st.session_state["major_tick"], st.session_state["minor_tick"] = major, minor
    st.session_state["peak_decimals"] = 0 if unit == "nm" else 2


def _x_unit_changed():
    _axis_unit_ticks(st.session_state["x_unit"])


def _y_mode_changed():
    """A Tauc plot puts photon energy on the x axis: its ticks follow; leaving it, the chosen unit's ticks return."""
    unit = "eV" if st.session_state["y_mode"] == "tauc" else st.session_state.get("x_unit", "nm")
    _axis_unit_ticks(unit if unit in UNIT_TICKS else "nm")


def _input_defaults():
    """(x unit, (mode, percent) or None) to use for files whose header names neither."""
    unit = st.session_state.get("input_x_unit", "nm")
    unit = unit if unit in X_UNITS else "nm"
    choice = st.session_state.get("input_y_mode", "auto")
    modes = {"T%": ("T", True), "T": ("T", False), "A": ("A", False), "R%": ("R", True), "R": ("R", False), "KM": ("KM", False)}
    return unit, modes.get(choice)


VALUE_KIND_MODES = {"T%": ("T", True), "T": ("T", False), "A": ("A", False), "R%": ("R", True), "R": ("R", False), "KM": ("KM", False),
                    "LR": ("LR", False)}     # log10(1/R): reflectance exported as "Abs"; chosen by hand only


def data_mode(spectrum, with_source=False):
    """(mode, percent) of a spectrum's stored values: the header's, or the input default when the header said nothing.
    With ``with_source`` a third value tells where it came from (header, header_letter, guessed, input_default)."""
    meta = spectrum.metadata
    _, default_mode = _input_defaults()
    if meta.get("y_mode_guessed") and default_mode is not None:
        result = (*default_mode, "input_default")
    else:
        result = (meta.get("y_mode", "unknown"), bool(meta.get("y_percent", False)), meta.get("y_mode_source", "header"))
    return result if with_source else result[:2]


def spectrum_mode(i, spectrum, with_source=False):
    """data_mode, unless the kind of values was set by hand for spectrum i (its settings panel)."""
    choice = st.session_state.get(f"ymode_{i}", "auto")
    if choice in VALUE_KIND_MODES:
        result = (*VALUE_KIND_MODES[choice], "manual")
        return result if with_source else result[:2]
    return data_mode(spectrum, with_source)


def _mark_chosen(flag):
    """The person moved a range slider: the range is theirs, not the initial one."""
    st.session_state[flag] = True


# ===== サイドバー =====

st.sidebar.caption(f"Last updated: {LAST_UPDATED}")
_file_epoch = st.session_state.get("_file_epoch", 0)
st.sidebar.header(T["data_header"])
st.sidebar.caption(T["native_help"])
_upload_key = f"spectra_upload_{_file_epoch}"
uploaded_files = st.sidebar.file_uploader(
    T["data_upload"], type=list(SUPPORTED_EXTENSIONS), accept_multiple_files=True,
    key=_upload_key, on_change=_uploaded_files_changed, args=(_upload_key,),
)
if st.session_state.get("_upload_error"):
    st.sidebar.error(T["duplicate_names"] + st.session_state["_upload_error"])
with st.sidebar.expander(ui("ヘッダーに記載がないときの読み方", "Reading files whose header says nothing")):
    st.selectbox(ui("横軸の単位（記載がないとき）", "Wavelength unit (when not stated)"), list(X_UNITS), key="input_x_unit",
                 format_func=lambda u: X_UNIT_TEXT[u],
                 help=ui("「Wavelength (nm)」「eV」などの見出しがあればそれを優先します。見出しのない 2 列のテキストはこの単位で読みます。",
                         "A header such as 'Wavelength (nm)' or 'eV' takes precedence. Two-column text without a header is read in this unit."))
    st.selectbox(ui("値の種類（記載がないとき）", "Kind of value (when not stated)"), list(INPUT_Y_MODES), key="input_y_mode",
                 format_func=lambda m: {"auto": ui("自動（値の範囲から判断）", "Automatic (from the values)"), "T%": "%T", "T": ui("T（0〜1）", "T (0–1)"),
                                        "A": ui("吸光度 Abs", "Absorbance"), "R%": "%R", "R": ui("R（0〜1）", "R (0–1)"), "KM": "F(R)"}[m],
                 help=ui("「%T」「Abs.」「%R」などの見出しがあればそれを優先します。見出しのない値は、0〜100 なら %T、0〜1 なら T、それ以外は吸光度と読みます。"
                         "見出しのない反射率データはここで %R を選んでください。",
                         "A header such as '%T', 'Abs.' or '%R' takes precedence. Values without one are read as %T (0–100), T (0–1) or absorbance (otherwise). "
                         "Choose %R here for reflectance data without a header."))
_default_x_unit, _default_y_mode = _input_defaults()

active = []
for _source_name, _source_bytes in st.session_state.get("_spectra_bytes", {}).items():
    try:
        _spectra = read_spectra(_source_bytes, _source_name, default_x_unit=_default_x_unit, default_y_mode=_default_y_mode)
        for _spectrum in _spectra:
            _name = _source_name if len(_spectra) == 1 else f"{_source_name} [{_spectrum.name}]"
            active.append(LoadedSpectrum(_name, _source_name, _spectrum))
    except UvVisParseError as _error:
        st.error(T["read_error"] + f"{_source_name}: {_error}")

_new_names = [item.name for item in active]
_old_names = st.session_state.get("_spectrum_names")
if _old_names is not None and _old_names != _new_names:
    _remap_file_session_state(_old_names, _new_names, SPECTRUM_KEY_TEMPLATES)
st.session_state["_spectrum_names"] = _new_names
if active:
    st.sidebar.caption(T["scan_count"].format(files=len(st.session_state.get("_spectra_bytes", {})), scans=len(active)))
if active and not uploaded_files:
    st.sidebar.caption(T["restored"] + ", ".join(sorted({item.source for item in active})))
_seen_sources = set()
for _item in active:
    if _item.source in _seen_sources:
        continue
    _seen_sources.add(_item.source)
    _summary = condition_summary(_item.spectrum)
    if _summary:
        st.sidebar.caption(f"{_item.source}: {_summary}")
    if _item.spectrum.metadata.get("y_mode_guessed") and _default_y_mode is None:
        _mode, _percent = data_mode(_item.spectrum)
        st.sidebar.caption(ui(f"{_item.source}: 値の種類の記載がないため {'%' if _percent else ''}{_mode} として読みました。",
                              f"{_item.source}: no header names the values; read as {'%' if _percent else ''}{_mode}."))

# ----- saved projects (below the data: a new figure starts from the measurement files)
st.sidebar.header(T["session_header"])
st.sidebar.caption(T["project_help"])
session_upload = st.sidebar.file_uploader(
    T["load_session"], type=["json"], key="_session_upload",
    on_change=_open_uploaded_project,
)
if st.session_state.pop("_project_loaded", False):
    st.sidebar.success(T["project_loaded"])
if st.session_state.get("_project_error"):
    st.sidebar.error(T["project_error"] + st.session_state["_project_error"])
if LOCAL_DATA_DIR and (LOCAL_DATA_DIR / "autosave.json").is_file() and not st.session_state.get("_spectra_bytes"):
    st.sidebar.button(T["resume_local"], on_click=_open_local_autosave, **FULL_WIDTH["button"])
st.sidebar.button(T["new_project"], on_click=_new_project, **FULL_WIDTH["button"])
autosave_status = st.sidebar.empty()

# ----- graph settings
st.sidebar.header(T["graph_settings"])
_data_min = min(float(item.spectrum.x.min()) for item in active) if active else 200.0
_data_max = max(float(item.spectrum.x.max()) for item in active) if active else 2500.0
_slider_lo = max(X_LIMITS[0], float(np.floor(_data_min / 100) * 100)) if active else 100.0
_slider_hi = min(X_LIMITS[1], float(np.ceil(_data_max / 100) * 100)) if active else 3300.0
if _slider_hi <= _slider_lo:
    _slider_hi = _slider_lo + 100.0
_full_range = (float(max(_slider_lo, np.floor(_data_min / 10) * 10)), float(min(_slider_hi, np.ceil(_data_max / 10) * 10)))
if active and st.session_state.get("xrange") is None:
    st.session_state["xrange"] = _full_range
if active and st.sidebar.button(T["data_range"], **FULL_WIDTH["button"]):
    st.session_state["xrange"] = _full_range
_current = st.session_state.get("xrange") or (200.0, 2500.0)
_current = (float(min(max(_current[0], _slider_lo), _slider_hi - 10)), float(min(max(_current[1], _slider_lo + 10), _slider_hi)))
if _current[0] >= _current[1]:
    _current = (_slider_lo, _slider_hi)
st.session_state["xrange"] = _current
xrange = st.sidebar.slider(T["xrange"], _slider_lo, _slider_hi, step=10.0, key="xrange")
x_min, x_max = float(xrange[0]), float(xrange[1])

_widget_default("y_mode", "as_measured")
y_mode = st.sidebar.selectbox(ui("縦軸の量", "Quantity on the y axis"), list(Y_MODES), key="y_mode", on_change=_y_mode_changed,
    format_func=lambda m: {"as_measured": ui("測定値のまま", "As measured"), "T": ui("透過率 T", "Transmittance T"),
                           "A": ui("吸光度 A = −log₁₀T", "Absorbance A = −log₁₀T"), "R": ui("反射率 R", "Reflectance R"),
                           "KM": ui("Kubelka–Munk F(R) = (1−R)²/2R", "Kubelka–Munk F(R) = (1−R)²/2R"),
                           "tauc": ui("Tauc プロット (αhν)^{1/n} vs hν", "Tauc plot (αhν)^{1/n} vs hν")}[m],
    help=ui("透過率と吸光度は互いに換算できます（T ↔ A）。反射率と F(R) も同様です（R ↔ F(R)）。透過率のデータを反射率にはできません。"
            "Tauc プロットでは横軸が光子エネルギー (eV) になり、α は吸光度（透過データ）または F(R)（反射データ）に比例するとして描きます。",
            "Transmittance and absorbance convert into each other (T ↔ A), as do reflectance and F(R). Transmittance data cannot become reflectance. "
            "The Tauc plot puts photon energy (eV) on the x axis; α is taken proportional to the absorbance (transmission data) or to F(R) (reflection data)."))
if y_mode in ("T", "R"):
    y_percent = st.sidebar.checkbox(ui("% で表示（外すと 0〜1）", "Show in % (otherwise 0–1)"), value=_widget_default("y_percent", True, checkbox=True), key="y_percent")
else:
    y_percent = bool(st.session_state.get("y_percent", True))
if y_mode == "tauc":
    _widget_default("tauc_transition", "direct")
    tauc_transition = st.sidebar.selectbox(ui("遷移の種類（n）", "Transition (n)"), list(TAUC_TRANSITIONS), key="tauc_transition",
        format_func=lambda t: {"direct": ui("直接許容 n = 1/2 → (αhν)²", "Direct allowed, n = 1/2 → (αhν)²"),
                               "indirect": ui("間接許容 n = 2 → (αhν)^{1/2}", "Indirect allowed, n = 2 → (αhν)^{1/2}"),
                               "direct_forbidden": ui("直接禁制 n = 3/2 → (αhν)^{2/3}", "Direct forbidden, n = 3/2 → (αhν)^{2/3}"),
                               "indirect_forbidden": ui("間接禁制 n = 3 → (αhν)^{1/3}", "Indirect forbidden, n = 3 → (αhν)^{1/3}")}[t])
    tauc_fit_on = st.sidebar.checkbox(ui("直線部を当てはめて E_g を求める", "Fit the linear part and extrapolate E_g"),
                                      value=_widget_default("tauc_fit", True, checkbox=True), key="tauc_fit")
    _e_lo, _e_hi = range_in_unit(x_min, x_max, "eV")
    _e_lo, _e_hi = max(ENERGY_LIMITS[0], float(np.floor(_e_lo * 20) / 20)), min(ENERGY_LIMITS[1], float(np.ceil(_e_hi * 20) / 20))
    _tr = st.session_state.get("tauc_range")
    _span = _e_hi - _e_lo
    if not (isinstance(_tr, (list, tuple)) and len(_tr) == 2 and _e_lo <= _tr[0] < _tr[1] <= _e_hi):
        st.session_state["tauc_range"] = (round(_e_lo + 0.45 * _span, 2), round(_e_lo + 0.7 * _span, 2))
        st.session_state["tauc_range_set"] = False          # an initial range, not one chosen for this edge
    tauc_range = st.sidebar.slider(ui("当てはめる範囲 (eV)", "Fit range (eV)"), _e_lo, _e_hi, step=0.01, key="tauc_range",
                                   on_change=_mark_chosen, args=("tauc_range_set",),
                                   help=ui("吸収端の直線部分を選びます。直線を Y = 0 まで延長した交点が E_g です。"
                                           "初期値のままでは QC は「未評価」になります（吸収端に合わせて選ばれていないため）。",
                                           "Choose the linear part of the absorption edge; the line extrapolated to Y = 0 gives E_g. "
                                           "Left at its initial value, the QC reports it as not evaluated (not chosen for this edge)."))
    if tauc_fit_on and not st.session_state.get("tauc_range_set"):
        st.sidebar.caption(ui("当てはめ範囲はまだ初期値です。吸収端の直線部に合わせて動かしてください。",
                              "The fit range is still the initial one; move it onto the linear part of the edge."))
    tauc_baseline = st.sidebar.checkbox(ui("ベースライン交点法でも E_g を求める", "Also find E_g by the baseline intersection"),
                                        value=_widget_default("tauc_baseline", False, checkbox=True), key="tauc_baseline",
                                        help=ui("吸収端より下（ギャップ以下の吸収）の直線と、吸収端の直線の交点を E_g とします"
                                                "（Makuła ら, J. Phys. Chem. Lett. 2018）。ギャップ以下の吸収があると横軸切片は小さく出るため、その補正です。"
                                                "横軸切片の値はそのまま残し、両方を表に出します。",
                                                "E_g as the crossing of the edge line with a line fitted below the edge (Makuła et al., J. Phys. Chem. Lett. 2018). "
                                                "Sub-gap absorption pulls the axis intercept down; this corrects for it. The axis intercept stays, and both are listed.")) if tauc_fit_on else False
    if tauc_baseline:
        _br = st.session_state.get("tauc_baseline_range")
        _b_hi_limit = max(_e_lo + 0.02, float(tauc_range[0]))
        if not (isinstance(_br, (list, tuple)) and len(_br) == 2 and _e_lo <= _br[0] < _br[1] <= _e_hi):
            st.session_state["tauc_baseline_range"] = (round(_e_lo, 2), round(min(_b_hi_limit, _e_lo + 0.25 * _span), 2))
            st.session_state["tauc_baseline_set"] = False
        tauc_baseline_range = st.sidebar.slider(ui("ベースラインの範囲 (eV)", "Baseline range (eV)"), _e_lo, _e_hi, step=0.01, key="tauc_baseline_range",
                                                on_change=_mark_chosen, args=("tauc_baseline_set",),
                                                help=ui("吸収端より低エネルギー側の、なだらかな部分を選びます。当てはめ範囲と重ならないようにしてください。",
                                                        "Choose the flat part below the edge, without overlapping the fit range."))
        _widget_default("tauc_eg_method", "axis")
        tauc_eg_method = st.sidebar.radio(ui("図に書く E_g", "E_g written on the figure"), ["axis", "baseline"], horizontal=True, key="tauc_eg_method",
                                          format_func=lambda m: ui("横軸切片", "Axis intercept") if m == "axis" else ui("ベースライン交点", "Baseline crossing"))
    else:
        tauc_baseline_range, tauc_eg_method = None, "axis"
    show_eg = st.sidebar.checkbox(ui("図に E_g の値を書く", "Write E_g on the figure"), value=_widget_default("show_eg", True, checkbox=True), key="show_eg")
    x_unit = "eV"
    st.session_state.setdefault("x_unit", "nm")
else:
    tauc_transition, tauc_fit_on, tauc_range, show_eg = "direct", False, (2.0, 3.0), False
    tauc_baseline, tauc_baseline_range, tauc_eg_method = False, None, "axis"
    _widget_default("x_unit", "nm")
    x_unit = st.sidebar.selectbox(ui("横軸の単位", "x-axis unit"), list(X_UNITS), key="x_unit", format_func=lambda u: X_UNIT_TEXT[u],
                                  on_change=_x_unit_changed,
                                  help=ui("波長範囲は nm で指定し、表示だけを換えます（eV = 1239.84 / λ[nm]、cm⁻¹ = 10⁷ / λ[nm]）。",
                                          "The range is set in nm; only the display changes (eV = 1239.84 / λ[nm], cm⁻¹ = 10⁷ / λ[nm])."))
x_lo, x_hi = range_in_unit(x_min, x_max, x_unit)

_widget_default("normalize_mode", "none")
normalize_mode = st.sidebar.selectbox(ui("正規化", "Normalisation"), list(NORMALIZE_MODES), key="normalize_mode",
    format_func=lambda v: {"none": ui("しない", "None"), "max": ui("最大値 = 1", "Maximum = 1"),
                           "window": ui("指定範囲の最大値 = 1", "Maximum within a window = 1"),
                           "minmax": ui("最小 0・最大 1", "Minimum 0, maximum 1"), "at": ui("指定波長の値 = 1", "Value at a wavelength = 1"),
                           "area": ui("面積 = 1", "Unit area")}[v],
    help=ui("縦軸の換算のあとに掛けます。吸収スペクトルの形を比べるときに使います。T_lum などの指標は正規化前の値から計算します。",
            "Applied after the y-axis conversion, for comparing the shapes of absorption spectra. T_lum and the other indices are computed before it."))
if normalize_mode == "window":
    _nw = st.session_state.get("norm_window")
    if not (isinstance(_nw, (list, tuple)) and len(_nw) == 2 and x_min <= _nw[0] < _nw[1] <= x_max):
        st.session_state["norm_window"] = (x_min, x_max)
    norm_window = st.sidebar.slider(ui("正規化の基準範囲 (nm)", "Normalisation window (nm)"), x_min, x_max, step=1.0, key="norm_window")
else:
    norm_window = None
if normalize_mode == "at":
    _na = st.session_state.get("norm_at")
    if not isinstance(_na, (int, float)) or not x_min <= _na <= x_max:
        st.session_state["norm_at"] = float(min(max(550.0, x_min), x_max))
    norm_at = st.sidebar.number_input(ui("基準にする波長 (nm)", "Reference wavelength (nm)"), x_min, x_max, step=1.0, key="norm_at")
else:
    norm_at = None
stack = st.sidebar.checkbox(ui("積み重ねる（自動オフセット）", "Stack spectra (automatic offsets)"),
                            value=_widget_default("stack", False, checkbox=True), key="stack",
                            help=ui("表示順に下から積みます。外すと重ね描きで、各スペクトルの Y位置と倍率を手で決められます。",
                                    "Stacks in display order from the bottom. Otherwise the spectra are overlaid, with a Y position and scale factor each."))
global_offset = st.sidebar.slider(ui("オフセット（曲線の高さの倍率）", "Offset (multiple of the curve height)"), 0.0, 3.0,
                                  _widget_default("global_offset", 1.0), step=0.05, key="global_offset") if stack else 0.0
_widget_default("panel_columns", 1)
st.sidebar.selectbox(ui("図の列数", "Columns of panels"), list(range(1, MAX_PANEL_COLUMNS + 1)),
                     key="panel_columns", on_change=_apply_palette,
                     help=ui("2 以上にすると、下に出る一覧で各スペクトルを置く列を選べます。列ごとに描き、縦軸の目盛りは全列で共通です。"
                             "積み重ねは列ごとに下から積みます。列の中の並びは表示順です。列を増やしたら図の幅も広げてください（例：2段幅 180 mm）。",
                             "With 2 or more, pick each spectrum's column in the list that appears below. Each column is drawn on its own, "
                             "with the y scale shared by all columns; stacking starts again at the bottom of each column. Within a column the "
                             "spectra follow the display order. Widen the figure as well (for example, double column, 180 mm)."))
if panel_count() > 1:
    for _c in range(panel_count()):
        _widget_default(f"panel_title_{_c + 1}", "")
        st.sidebar.text_input(ui("列 {n} の見出し", "Title of column {n}").format(n=_c + 1), key=f"panel_title_{_c + 1}",
                              help=ui("各列の上に入る見出し（例：2 h）。軸のラベルと同じ書き方が使えます。空欄なら見出しなし。",
                                      "Shown above the column (e.g. 2 h). Same markup as the axis labels; leave empty for no title."))
    st.sidebar.markdown(ui("**各スペクトルの列**", "**Column of each spectrum**"))
    st.sidebar.caption(ui("スペクトルごとに置く列を選びます（左から 1, 2, …）。列の中の並びは表示順です。",
                          "Pick the column of each spectrum (1, 2, … from the left). Within a column the spectra follow the display order."))
    for _rank, _i in enumerate(spectrum_display_order(), start=1):
        if _i >= len(active):
            continue
        _name = plain(st.session_state.get(f"_val_lbl_{_i}") or os.path.splitext(active[_i].name)[0])
        st.session_state[f"col_{_i}"] = spectrum_panel(_i) + 1      # a column beyond the count folds into the last
        _name_box, _choice_box = st.sidebar.columns([2, 3])
        _name_box.markdown(f"<div style='padding-top:0.35rem;font-size:0.85rem;overflow-wrap:anywhere'>{_rank}. "
                           f"{html.escape(_name)}</div>", unsafe_allow_html=True)
        _choice_box.radio(_name, list(range(1, panel_count() + 1)), key=f"col_{_i}", horizontal=True,
                          label_visibility="collapsed", on_change=_apply_palette)
    st.sidebar.button(ui("表示順で列に振り分ける", "Spread over the columns in display order"), on_click=_spread_columns,
                      **FULL_WIDTH["button"],
                      help=ui("表示順に、各列へ同じ数ずつ振り分けます（例：9 本を 3 列なら 3 本ずつ）。",
                              "Assigns the spectra to the columns in display order, the same number to each (9 spectra in 3 columns: 3 each)."))
if "show_legend" not in st.session_state:
    st.session_state["show_legend"] = True
show_legend = st.sidebar.checkbox(T["show_legend_cb"], key="show_legend")
_widget_default("legend_loc", "upper right")
legend_loc = st.sidebar.selectbox(ui("凡例の位置", "Legend position"), list(LEGEND_LOCATIONS), key="legend_loc",
    format_func=lambda v: {"best": ui("自動", "Automatic"), "upper right": ui("右上", "Upper right"), "upper left": ui("左上", "Upper left"),
                           "lower right": ui("右下", "Lower right"), "lower left": ui("左下", "Lower left"),
                           "center right": ui("右中央", "Centre right"), "center left": ui("左中央", "Centre left"),
                           "upper center": ui("上中央", "Upper centre"), "lower center": ui("下中央", "Lower centre"),
                           "outside right": ui("図の外（右）", "Outside, right")}[v]) if show_legend else "upper right"
if show_legend:
    _lg1, _lg2 = st.sidebar.columns(2)
    legend_ncol = int(_lg1.number_input(ui("凡例の列数", "Legend columns"), 1, 6, value=_widget_default("legend_ncol", 1, number=True), step=1, key="legend_ncol"))
    _lg2.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
    legend_fit = _lg2.checkbox(ui("図に収める", "Keep inside the figure"), value=_widget_default("legend_fit", True, checkbox=True), key="legend_fit",
                               help=ui("凡例が図や軸の枠からはみ出すときに、自動で収めます。「図の外（右）」では軸を左に縮めて凡例の場所を空け、"
                                       "図の中では凡例の文字を必要なだけ小さくします（下限 4 pt）。項目が多いときは列数を増やすと文字を小さくせずに済みます。",
                                       "Keeps the legend from running off the figure or the axes. 'Outside, right' narrows the axes to make room; "
                                       "inside the axes the legend text shrinks as far as needed (4 pt at least). With many entries, more columns avoid the shrinking."))
else:
    legend_ncol, legend_fit = 1, True

st.sidebar.subheader(T["tick_settings"])
show_yticks = st.sidebar.checkbox(ui("縦軸の目盛りを表示", "Show y-axis ticks"), value=_widget_default("show_yticks", True, checkbox=True), key="show_yticks")
_yc1, _yc2 = st.sidebar.columns(2)
yrange_auto = _yc1.checkbox(ui("縦軸 自動", "y auto"), value=_widget_default("yrange_auto", True, checkbox=True), key="yrange_auto")
y_major_tick = _yc2.number_input(ui("縦軸 主目盛り（0=自動）", "y major tick (0=auto)"), min_value=0.0, max_value=1e6,
                                 value=_widget_default("y_major_tick", 0.0, number=True), step=1.0, format="%g", key="y_major_tick")
if not yrange_auto:
    _yr = st.session_state.get("yrange")
    if not (isinstance(_yr, (list, tuple)) and len(_yr) == 2 and _yr[0] < _yr[1]):
        st.session_state["yrange"] = (0.0, 100.0)
    if st.session_state.get("_yrange_signature") != tuple(st.session_state["yrange"]):
        st.session_state["_yrange_lo"], st.session_state["_yrange_hi"] = (float(v) for v in st.session_state["yrange"])
        st.session_state["_yrange_signature"] = tuple(st.session_state["yrange"])
    _yr1, _yr2 = st.sidebar.columns(2)
    _yr1.number_input(ui("縦軸 下端", "y minimum"), step=1.0, format="%g", key="_yrange_lo", on_change=_update_yrange)
    _yr2.number_input(ui("縦軸 上端", "y maximum"), step=1.0, format="%g", key="_yrange_hi", on_change=_update_yrange)
    if not st.session_state["_yrange_lo"] < st.session_state["_yrange_hi"]:
        st.sidebar.warning(ui("縦軸の下端は上端より小さくしてください。", "The y minimum must be below the y maximum."))
    yrange = tuple(st.session_state["yrange"])
else:
    yrange = None
_major_default, _minor_default = UNIT_TICKS[x_unit]
major_tick = st.sidebar.number_input(f"{T['major_tick']} ({X_UNIT_TEXT[x_unit]})", min_value=1e-3, max_value=1e6,
                                     value=_widget_default("major_tick", _major_default, number=True), step=_major_default / 2, format="%g", key="major_tick")
show_minor = st.sidebar.checkbox(T["show_minor_cb"], value=_widget_default("show_minor", True, checkbox=True), key="show_minor")
minor_tick = st.sidebar.number_input(f"{T['minor_tick']} ({X_UNIT_TEXT[x_unit]})", min_value=1e-4, max_value=1e6,
                                     value=_widget_default("minor_tick", _minor_default, number=True), step=_minor_default / 2, format="%g", key="minor_tick") if show_minor else None

# ----- axis labels: the defaults follow the unit and the quantity until the text is edited
st.sidebar.subheader(ui("軸のラベル", "Axis labels"))


def _data_y_label():
    """The y title for 'as measured': the kind of the first visible spectrum's values."""
    for i in spectrum_display_order():
        if i < len(active) and st.session_state.get(f"vis_{i}", True) is not False:
            mode, percent = spectrum_mode(i, active[i].spectrum)
            if mode == "T":
                return "Transmittance (%)" if percent else "Transmittance"
            if mode == "R":
                return "Reflectance (%)" if percent else "Reflectance"
            if mode == "A":
                return "Absorbance"
            if mode == "KM":
                return Y_MODE_LABELS["KM"]
            if mode == "LR":
                return "log(1/<i>R</i>)"
            return active[i].spectrum.metadata.get("y_unit") or "Intensity (a.u.)"
    return "Intensity (a.u.)"


if y_mode == "tauc":
    _auto_y = TAUC_LABELS[tauc_transition]
elif y_mode in ("T", "R"):
    _auto_y = Y_MODE_LABELS[y_mode] if y_percent else Y_MODE_LABELS[y_mode].split(" (")[0]
elif y_mode == "as_measured":
    _auto_y = _data_y_label()
else:
    _auto_y = Y_MODE_LABELS[y_mode]
_auto_x = X_UNIT_LABELS[x_unit]
_previous_auto = st.session_state.get("_auto_labels") or {}
for _axis, _auto in (("x", _auto_x), ("y", _auto_y)):
    _label_key = f"{_axis}_label"
    _current_label = st.session_state.get(_label_key)
    if _current_label is None or _current_label == _previous_auto.get(_axis):
        st.session_state[_label_key] = _auto
st.session_state["_auto_labels"] = {"x": _auto_x, "y": _auto_y}
_axis_label_help = ui(
    "グラフ描画appと同じ書き方です。文字を選んで Ctrl+I で斜体、Ctrl+B で太字、Ctrl+,（カンマ）で下付き、"
    "Ctrl+.（ピリオド）で上付き（Mac は ⌘ でも可）。入力欄では `<i>λ</i>`、`_{lum}`、`^{-1}` のような記号で出て、"
    "Enter で図に反映されます。単位や量を変えると、書き換えていないラベルは自動で追従します。空欄にするとラベルを出しません。",
    "Same markup as the graph app. Select text and press Ctrl+I for italic, Ctrl+B bold, Ctrl+, (comma) subscript, "
    "Ctrl+. (period) superscript (⌘ on a Mac). The box shows codes such as `<i>λ</i>`, `_{lum}`, `^{-1}`; press Enter "
    "to update the figure. A label you have not edited follows the unit and the quantity. Leave empty for no label.")
x_title = st.sidebar.text_input(ui("横軸", "x axis"), key="x_label", help=_axis_label_help)
y_title = st.sidebar.text_input(ui("縦軸", "y axis"), key="y_label", help=_axis_label_help)
st.sidebar.caption(ui("例：`Wavelength, <i>λ</i> (nm)`、`(<i>αhν</i>)^{2} (a.u.)`、`VO_{2}`。試料のラベルも同じ書き方です。",
                      "e.g. `Wavelength, <i>λ</i> (nm)`, `(<i>αhν</i>)^{2} (a.u.)`, `VO_{2}`. Sample labels use the same markup."))

# ----- processing
with st.sidebar.expander(ui("前処理（平滑化）", "Processing (smoothing)")):
    smooth_on = st.checkbox(ui("Savitzky–Golay 平滑化", "Savitzky–Golay smoothing"), value=_widget_default("smooth_on", False, checkbox=True), key="smooth_on",
                            help=ui("検出器・光源の切り替え波長付近のノイズを均すときに使います。換算の前に、測定値のまま掛けます。",
                                    "Evens out noise, e.g. around the detector / lamp change wavelengths. Applied to the stored values before any conversion."))
    _sc1, _sc2 = st.columns(2)
    smooth_window = _sc1.number_input(ui("窓（点）", "Window (points)"), 3, 101, value=_widget_default("smooth_window", 11, number=True), step=2, key="smooth_window")
    smooth_order = _sc2.number_input(ui("多項式の次数", "Polynomial order"), 1, 5, value=_widget_default("smooth_order", 3, number=True), key="smooth_order")

# ----- peaks
with st.sidebar.expander(ui("ピーク位置の表示", "Peak positions")):
    show_peaks = st.checkbox(ui("極大・極小の位置を表示", "Mark maxima / minima"), value=_widget_default("show_peaks", False, checkbox=True), key="show_peaks")
    _widget_default("peak_kind", "max")
    peak_kind = st.radio(ui("種類", "Kind"), ["max", "min"], horizontal=True, key="peak_kind",
                         format_func=lambda k: ui("極大（吸収ピークなど）", "Maxima (absorption peaks …)") if k == "max" else ui("極小（透過率の谷など）", "Minima (transmission dips …)"))
    peak_prom = st.slider(ui("感度（高さに対する突出の割合）", "Sensitivity (prominence relative to the height)"), 0.005, 0.9,
                          _widget_default("peak_prom", 0.05, number=False), step=0.005, key="peak_prom")
    peak_distance = st.number_input(ui("最小間隔 (nm)", "Minimum separation (nm)"), 0.0, 10000.0,
                                    value=_widget_default("peak_distance", 10.0, number=True), step=1.0, format="%g", key="peak_distance",
                                    help=ui("近いピークの一方だけを残す間隔。波長で数え、eV や cm⁻¹ の表示でも同じです。",
                                            "Peaks closer than this keep only the more prominent one; counted in wavelength whatever the axis unit."))
    _pk1, _pk2 = st.columns(2)
    peak_decimals = _pk1.number_input(ui("小数桁", "Decimals"), 0, 3, value=_widget_default("peak_decimals", 0 if x_unit == "nm" else 2, number=True), key="peak_decimals")
    peak_label_rotate = _pk2.checkbox(ui("縦書き", "Rotate labels"), value=_widget_default("peak_label_rotate", False, checkbox=True), key="peak_label_rotate")

# ----- marks and bands
with st.sidebar.expander(ui("注記の破線・帯（UV / Vis / NIR など）", "Guide lines and bands (UV / Vis / NIR …)")):
    _widget_default("marks_text", "")
    st.text_area(ui("1 行に 1 つ（横軸の単位で）", "One per line (in the x-axis unit)"), key="marks_text", height=120,
                 help=ui("破線：`550` や `550 <i>T</i>_{lum}`（値とラベル）。帯：`780-2500 NIR`（範囲とラベル）。`#` 以降はメモ。"
                         "値は図の横軸と同じ単位です（nm 表示なら nm、Tauc プロットなら eV）。",
                         "Guide line: `550` or `550 <i>T</i>_{lum}` (value and label). Band: `780-2500 NIR` (range and label). `#` starts a note. "
                         "Values are in the unit shown on the x axis (nm, or eV on a Tauc plot)."))
    st.button(ui("UV / Vis / NIR の帯を追加", "Add UV / Vis / NIR bands"), **FULL_WIDTH["button"], key="_band_preset", on_click=_add_band_preset)
    marks, bands = parse_marks(st.session_state.get("marks_text", ""))
    _mk1, _mk2 = st.columns(2)
    _widget_default("marks_style", "dashed")
    marks_style = _mk1.selectbox(ui("線種", "Line style"), ["dashed", "dotted", "solid", "dashdot"], key="marks_style",
                                 format_func=lambda v: {"dashed": ui("破線", "Dashed"), "dotted": ui("点線", "Dotted"), "solid": ui("実線", "Solid"), "dashdot": ui("一点鎖線", "Dash-dot")}[v])
    _widget_default("marks_color", "#555555")
    marks_color = _mk2.color_picker(ui("線の色", "Line colour"), key="marks_color")
    _mk3, _mk4 = st.columns(2)
    _widget_default("marks_label_mode", "top")
    marks_label_mode = _mk3.selectbox(ui("ラベル", "Labels"), ["top", "rotated", "none"], key="marks_label_mode",
                                      format_func=lambda v: {"top": ui("上に横書き", "Above, upright"), "rotated": ui("上に縦書き", "Above, rotated"), "none": ui("なし", "None")}[v])
    marks_fontsize = _mk4.number_input(ui("文字サイズ (pt)", "Font size (pt)"), 4, 20, value=_widget_default("marks_fontsize", 7, number=True), key="marks_fontsize")
    _mk5, _mk6 = st.columns(2)
    marks_show_value = _mk5.checkbox(ui("値も書く", "Show the value"), value=_widget_default("marks_show_value", True, checkbox=True), key="marks_show_value")
    marks_decimals = _mk6.number_input(ui("値の小数桁", "Decimals"), 0, 3, value=_widget_default("marks_decimals", 0, number=True), key="marks_decimals")
    _mk7, _mk8 = st.columns(2)
    _widget_default("bands_color", "#BBBBBB")
    bands_color = _mk7.color_picker(ui("帯の色", "Band colour"), key="bands_color")
    bands_alpha = _mk8.slider(ui("帯の濃さ", "Band opacity"), 0.0, 1.0, _widget_default("bands_alpha", 0.25), step=0.05, key="bands_alpha")
    bands_label = st.checkbox(ui("帯のラベルを表示", "Show band labels"), value=_widget_default("bands_label", True, checkbox=True), key="bands_label")

# ----- zoom inset
with st.sidebar.expander(ui("拡大図", "Zoom inset")):
    show_zoom = st.checkbox(ui("拡大図を表示", "Show zoom inset"), value=_widget_default("show_zoom", False, checkbox=True), key="show_zoom")
    _zr = st.session_state.get("zoom_range")
    if not (isinstance(_zr, (list, tuple)) and len(_zr) == 2 and x_min <= _zr[0] < _zr[1] <= x_max):
        st.session_state["zoom_range"] = (float(x_min + 0.3 * (x_max - x_min)), float(x_min + 0.5 * (x_max - x_min)))
    zoom_range = st.slider(ui("拡大する波長範囲 (nm)", "Inset wavelength range (nm)"), x_min, x_max, step=1.0, key="zoom_range")
    _widget_default("zoom_location", "upper left")
    zoom_location = st.selectbox(ui("拡大図の位置", "Inset position"), ["upper left", "upper right", "lower left", "lower right"],
        format_func=lambda value: {"upper left": ui("左上", "Upper left"), "upper right": ui("右上", "Upper right"), "lower left": ui("左下", "Lower left"), "lower right": ui("右下", "Lower right")}[value], key="zoom_location")
    annotation_font_size = st.slider(ui("注記の文字サイズ", "Annotation font size"), 4, 20, _widget_default("annotation_font_size", 7), key="annotation_font_size")

# ----- optical indices
with st.sidebar.expander(ui("光学指標（T_lum・T_sol・範囲の平均）", "Optical indices (T_lum, T_sol, range average)")):
    show_indices = st.checkbox(ui("図の下に表を出す", "Show the table under the figure"), value=_widget_default("show_indices", False, checkbox=True), key="show_indices")
    indices_decimals = st.number_input(ui("小数桁", "Decimals"), 0, 3, value=_widget_default("indices_decimals", 1, number=True), key="indices_decimals")
    st.caption(ui("T_lum：CIE 1931 の視感度 ȳ(λ) で重み付けした 380〜780 nm の平均。T_sol・T_vis・T_nir・T_uv：AM1.5G（ASTM G173-03）で重み付けした 300〜2500・380〜780・780〜2500・300〜380 nm の平均。"
                  "反射率のデータでは R の平均（顔料の NIR 日射反射率）になります。正規化やオフセットの前の値から計算します。",
                  "T_lum: 380–780 nm average weighted by the CIE 1931 photopic ȳ(λ). T_sol, T_vis, T_nir, T_uv: averages weighted by AM1.5G (ASTM G173-03) over 300–2500, 380–780, 780–2500 and 300–380 nm. "
                  "Reflectance data give the same averages of R (the NIR solar reflectance of pigments). Computed before normalisation and offsets."))
    st.caption(ui("ISO 9050 / JIS R 3106 の値ではありません（光源の重みなし、日射は AM1.5G）。",
                  "Not ISO 9050 / JIS R 3106 values (no illuminant weighting; solar = AM1.5G)."))
    avg_on = st.checkbox(ui("指定した範囲の平均も出す", "Also average over a chosen range"), value=_widget_default("avg_on", True, checkbox=True), key="avg_on")
    if avg_on:
        _av1, _av2 = st.columns(2)
        avg_low = _av1.number_input(ui("下限 (nm)", "From (nm)"), min_value=100.0, max_value=25000.0, value=_widget_default("avg_low", 400.0, number=True), step=10.0, format="%g", key="avg_low")
        avg_high = _av2.number_input(ui("上限 (nm)", "To (nm)"), min_value=100.0, max_value=25000.0, value=_widget_default("avg_high", 700.0, number=True), step=10.0, format="%g", key="avg_high")
        _widget_default("avg_weight", "none")
        avg_weight = st.selectbox(ui("重み", "Weighting"), list(AVERAGE_WEIGHTS), key="avg_weight",
            format_func=lambda w: {"none": ui("なし（単純平均）", "None (plain average)"), "photopic": ui("視感度 ȳ(λ)", "Photopic ȳ(λ)"),
                                   "am15g": ui("太陽光 AM1.5G", "Solar AM1.5G")}[w])
        st.caption(ui("1 nm 刻みに線形補間した値を範囲で積分し、範囲の幅（重みありなら重みの積分）で割ります。測定点の間隔が不均一でも、各波長を同じ重みで数えます。",
                      "The spectrum, interpolated linearly onto a 1 nm grid, is integrated over the range and divided by its width (or by the integral of the weight). "
                      "Every wavelength counts the same even where the points are unevenly spaced."))
        if avg_low >= avg_high:
            st.warning(ui("下限が上限以上です。平均は計算しません。", "The lower end is not below the upper end; no average is computed."))
    else:
        avg_low, avg_high, avg_weight = (float(st.session_state.get("avg_low", 400.0)), float(st.session_state.get("avg_high", 700.0)),
                                         st.session_state.get("avg_weight", "none"))
# A chosen range with the ends the wrong way round gives no value (NOT EVALUATED), never a swapped range.
index_extra_bands = {"avg": (avg_weight, float(avg_low), float(avg_high))} if avg_on else {}

# ----- QC thresholds (provisional: no established values; the person can change them)
with st.sidebar.expander(ui("QC の判定基準（暫定）", "QC criteria (provisional)")):
    st.caption(ui("確立した基準がない項目の、暫定の閾値です。用途や装置に合わせて変えてください。作業ファイルに保存されます。",
                  "Provisional thresholds for items without established criteria. Adjust them to your use and instrument; they are saved with the project."))
    for _key, _label, _step, _help in (
            ("min_points", ui("スペクトルの最少点数", "Minimum points per spectrum"), 1, ui("これ未満は CAUTION。", "CAUTION below this.")),
            ("fit_min_points", ui("当てはめの最少点数", "Minimum points in a fit"), 1, ui("これ未満は CAUTION（3 点未満は計算上 FAIL）。", "CAUTION below this (FAIL below 3, by arithmetic).")),
            ("eg_shift_caution", ui("ΔE_g の注意 (eV)", "ΔE_g caution (eV)"), 0.01, ui("範囲の両端を幅の ±10 % 動かしたときの E_g の変化。報告する桁に合わせてください。", "Change of E_g when the range ends move by ±10 % of the width; match the digits you report.")),
            ("eg_shift_warning", ui("ΔE_g の警告 (eV)", "ΔE_g warning (eV)"), 0.01, ui("これを超えると WARNING。", "WARNING above this.")),
            ("curvature_pct", ui("残差の曲がり (%)", "Residual curvature (%)"), 0.5, ui("残差に当てはめた二次成分の振幅 ÷ 直線の上昇幅。", "Amplitude of a quadratic fitted to the residuals ÷ the line's rise.")),
            ("extrapolation", ui("外挿の距離（範囲幅の倍数）", "Extrapolation (range widths)"), 0.1, ui("（範囲の下端 − E_g）÷ 範囲幅。", "(lower end − E_g) ÷ range width.")),
            ("abs_max", ui("吸光度の上限", "Absorbance limit"), 0.1, ui("迷光で直線性が崩れ始める目安。お使いの装置の測光範囲に合わせてください。", "Where stray light starts to bend the response; set it to your instrument's photometric range."))):
        _default = QC.DEFAULT_THRESHOLDS[_key]
        _low, _high = QC.THRESHOLD_LIMITS[_key]
        st.number_input(_label, min_value=type(_default)(_low), max_value=type(_default)(_high),
                        value=_widget_default(f"qc_{_key}", _default, number=True), step=type(_default)(_step), key=f"qc_{_key}", help=_help,
                        format="%d" if isinstance(_default, int) else "%g")
qc_thresholds = QC.thresholds_from(st.session_state)

# ----- sample labels
_LR_OPTIONS = ["左", "右"]
_lr_fmt = lambda x: T["left"] if x == "左" else T["right"]
st.sidebar.subheader(T["sample_labels"])
show_side_labels = st.sidebar.checkbox(T["show_side_labels_cb"], value=_widget_default("show_side_labels", False, checkbox=True), key="show_side_labels")
if show_side_labels:
    _widget_default("label_side", "右")
    label_side = st.sidebar.radio(T["label_pos"], _LR_OPTIONS, format_func=_lr_fmt, horizontal=True, key="label_side")
    label_fontsize = st.sidebar.slider(T["label_fontsize"], 4, 28, _widget_default("label_fontsize", 9), key="label_fontsize")
    label_offset_x = st.sidebar.slider(T["label_offset_x"], -50.0, 100.0, _widget_default("label_offset_x", 2.0), step=0.5,
                                       help=T["label_offset_x_help"], key="label_offset_x")
    label_offset_y = st.sidebar.slider(T["label_offset_y"], -1.0, 2.0, _widget_default("label_offset_y", 0.5), step=0.05,
                                       help=T["label_offset_y_help"], key="label_offset_y")
else:
    label_side, label_fontsize, label_offset_x, label_offset_y = st.session_state.get("label_side", "右"), 9, 2.0, 0.5

# ----- figure size and export
st.sidebar.header(T["fig_size"])
if "figure_preset" not in st.session_state:
    # A new project starts in the graph app's look (88 × 70 mm); projects and styles bring their own values.
    st.session_state["figure_preset"] = "figapp"
    for _key, _value in FIGAPP_STYLE.items():
        st.session_state.setdefault(_key, _value)
for _key, _value in STYLE_DEFAULTS.items():
    st.session_state.setdefault(_key, _value)
st.session_state.setdefault("fig_width", mm_to_inches(88.0))
st.session_state.setdefault("fig_height", mm_to_inches(70.0))
st.sidebar.selectbox(ui("論文図のひな形", "Publication figure preset"), list(FIGURE_PRESETS_MM),
    format_func=lambda key: {"custom": ui("自由指定", "Custom"),
        "single": ui("1段幅の例 · 85 × 70 mm", "Single column example · 85 × 70 mm"),
        "double": ui("2段幅の例 · 180 × 120 mm", "Double column example · 180 × 120 mm"),
        "figapp": ui("グラフ描画appと同じ体裁 · 88 × 70 mm", "Graph app look · 88 × 70 mm")}[key],
    key="figure_preset", on_change=_apply_figure_preset)
st.sidebar.caption(ui("ひな形は寸法・文字サイズ・余白を設定します。「グラフ描画appと同じ体裁」は Arial 7 pt・目盛り 6.5 pt・細い線で、グラフ描画app・XRD Maker・Raman Maker の図と並べられます。",
                      "Presets set dimensions, font sizes and margins. 'Graph app look' uses Arial 7 pt, 6.5 pt ticks and thin lines to sit next to the graph app's, XRD Maker's and Raman Maker's figures."))
size_unit = st.sidebar.radio(ui("寸法の単位", "Size unit"), ["mm", "inch"], horizontal=True, key="size_unit")
_signature = (size_unit, st.session_state["fig_width"], st.session_state["fig_height"])
if st.session_state.get("_size_signature") != _signature:
    for _axis in ("width", "height"):
        _value = st.session_state[f"fig_{_axis}"]
        st.session_state[f"_figure_{_axis}"] = inches_to_mm(_value) if size_unit == "mm" else _value
    st.session_state["_size_signature"] = _signature
for _axis, _label in (("width", ui("図の幅", "Figure width")), ("height", ui("図の高さ", "Figure height"))):
    st.sidebar.number_input(f"{_label} ({size_unit})", min_value=25.0 if size_unit == "mm" else 25 / 25.4,
        max_value=508.0 if size_unit == "mm" else 20.0, step=1.0 if size_unit == "mm" else 0.1,
        format="%.2f", key=f"_figure_{_axis}", on_change=_update_figure_dimension, args=(_axis,))
fig_width, fig_height = st.session_state["fig_width"], st.session_state["fig_height"]
dpi_export = st.sidebar.selectbox(ui("出力 DPI", "Output DPI"), [300, 600, 1200], index=0, key="dpi_export",
                                  help=ui("PNG / TIFF の解像度。線グラフは 600〜1200 DPI が目安です（雑誌の line art の基準）。"
                                          "PowerPoint・Word に大きく貼るなら、拡大しても劣化しない SVG / PDF も使えます。",
                                          "Resolution of PNG / TIFF. Line graphs: 600–1200 DPI (journals' line-art rule). "
                                          "For large slides or documents, SVG / PDF do not blur when enlarged."))
st.session_state["font_size"] = float(st.session_state.get("font_size") or 7.0)
for _key in ("tick_font_size", "legend_font_size"):
    st.session_state[_key] = float(st.session_state.get(_key) or st.session_state["font_size"])
st.sidebar.caption(ui("文字の大きさ (pt)", "Text sizes (pt)"))
_size_columns = st.sidebar.columns(3)
for _column, _key, _label in ((_size_columns[0], "font_size", ui("軸ラベル", "Axis labels")),
                              (_size_columns[1], "tick_font_size", ui("目盛り", "Ticks")),
                              (_size_columns[2], "legend_font_size", ui("凡例", "Legend"))):
    _column.number_input(_label, min_value=4.0, max_value=28.0, step=0.5, format="%.1f", key=_key)
font_size = st.session_state["font_size"]
tick_font_size = st.session_state["tick_font_size"]
legend_font_size = st.session_state["legend_font_size"]
with st.sidebar.expander(ui("線・フォント・余白", "Lines, fonts and margins")):
    st.selectbox(ui("フォント", "Font family"), list(FONT_FAMILIES), key="font_family",
                 help=ui("グラフ描画appと同じ選択肢です。斜体・下付き・上付きも同じ書体で描きます。",
                         "The graph app's choices. Italics, subscripts and superscripts use the same font."))
    _actual_font = resolve_font(st.session_state["font_family"])
    if _actual_font != st.session_state["font_family"]:
        if _actual_font in METRIC_COMPATIBLE.get(st.session_state["font_family"], ()):
            st.caption(ui("この環境には {requested} がないため、字幅が同じ {actual} で描きます。"
                          "SVG には {requested} と書き込むので、手元で開けば {requested} になります。",
                          "{requested} is not installed here, so {actual} (same character widths) is used. "
                          "SVG files name {requested}, so they open in it on your computer.")
                       .format(requested=st.session_state["font_family"], actual=_actual_font))
        else:
            st.caption(ui("この環境では {actual} を使用します。", "This environment uses {actual}.").format(actual=_actual_font))
    for _key, _label in (("line_width", ui("スペクトルの線幅 (pt)", "Spectrum line width (pt)")),
                        ("reference_line_width", ui("注記・当てはめ線の線幅 (pt)", "Guide / fit line width (pt)")),
                        ("axes_line_width", ui("軸・目盛りの線幅 (pt)", "Axes and tick width (pt)"))):
        st.number_input(_label, .1, 5., step=.1, key=_key)
    st.number_input(ui("目盛りの長さ (pt)", "Tick length (pt)"), .5, 10., step=.5, key="tick_length",
                    help=ui("主目盛りの長さ。副目盛りはその半分です。", "Major tick length; minor ticks are half as long."))
    st.selectbox(ui("目盛りの向き", "Tick direction"), ["auto", "in", "out"], key="tick_direction",
                 format_func=lambda value: {"auto": ui("内向き（初期値）", "Inward (default)"),
                                            "in": ui("内向き", "Inward"), "out": ui("外向き", "Outward")}[value])
    st.checkbox(ui("上と右の枠線を描く", "Draw the top and right frame"), key="axes_box")
    for _key, _label in (("margin_left", ui("左余白 (%)", "Left margin (%)")),
                        ("margin_right", ui("右余白 (%)", "Right margin (%)")),
                        ("margin_bottom", ui("下余白 (%)", "Bottom margin (%)")),
                        ("margin_top", ui("上余白 (%)", "Top margin (%)"))):
        _fraction = st.session_state[_key]
        st.session_state[f"_percent_{_key}"] = round(100 * (1 - _fraction if _key in ("margin_right", "margin_top") else _fraction), 8)
        st.number_input(_label, 0., 100., step=1., key=f"_percent_{_key}", on_change=_update_margin, args=(_key,))
    st.checkbox(ui("背景を透明にする", "Transparent background"), key="transparent_background")
    st.checkbox(ui("SVGの文字を編集可能にする", "Keep SVG text editable"), key="svg_text_editable")
    st.caption(ui("編集可能なSVGの表示には、開くPCにも使用フォントが必要です。", "Editable SVG text uses fonts installed on the computer opening it."))
plot_style = {key: st.session_state[key] for key in STYLE_KEYS}
try:
    plot_style = validate_style_settings(plot_style, fill_defaults=True)
except ValueError as _error:
    st.sidebar.error(ui("余白の合計が100%未満になるよう調整してください。", "Adjust opposing margins so their sum is below 100%."))
    st.stop()
_label_height = top_labels_height(marks, bands, x_range=(x_lo, x_hi), label_mode=marks_label_mode, show_value=marks_show_value,
                                  decimals=marks_decimals, show_band_labels=bands_label, plain=plain,
                                  axes_width_points=fig_width * 72 * (plot_style["margin_right"] - plot_style["margin_left"]),
                                  font_size=marks_fontsize)
# Column titles sit above the panels (and above any guide labels there): keep room for them under the top edge
# (the margin setting itself is unchanged).
if panel_count() > 1 and any(_title.strip() for _title in panel_titles()):
    _title_room = (float(st.session_state.get("font_size") or 7.0) * 1.3 + 4 + _label_height) / 72 / fig_height
    plot_style["margin_top"] = max(min(plot_style["margin_top"], 1 - _title_room), plot_style["margin_bottom"] + 0.05)
if _label_height > 0:
    _needed_top = round(1 - (_label_height + 3) / (fig_height * 72), 3)
    if plot_style["margin_top"] > _needed_top + 0.002:
        st.sidebar.caption(ui(f"注記のラベルは図の上に出ます。上余白を {100 * (1 - _needed_top):.0f}% 以上にすると切れません。",
                              f"The guide labels sit above the axes; a top margin of {100 * (1 - _needed_top):.0f}% or more keeps them inside."))

with st.sidebar.expander(ui("作図スタイルの保存・読み込み", "Save and load figure styles")):
    st.caption(ui("寸法・線・フォント・ラベル位置を再利用できます。測定データや試料名は含みません。XRD Maker・Raman Maker のスタイルも開けます（共通の項目だけ取り込みます）。",
                  "Reuse dimensions, lines, fonts and label positions. Styles do not include measurements or sample names. XRD Maker and Raman Maker styles open too (shared settings only)."))
    st.file_uploader(ui("スタイルを開く (.json)", "Open figure style (.json)"), type=["json"], key="_style_upload", on_change=_open_style_template)
    if st.session_state.pop("_style_loaded", False):
        st.success(ui("作図スタイルを読み込みました。", "Figure style loaded."))
    if st.session_state.get("_style_error"):
        st.error(st.session_state["_style_error"])
    st.download_button(ui("スタイルを保存 (.json)", "Save figure style (.json)"),
        encode_style_template(dict(st.session_state)), file_name="uvvisnir_figure_style.json", mime="application/json", **FULL_WIDTH["download_button"])

st.sidebar.divider()


# ===== メインエリア =====

show_panel = st.toggle(T["show_panel"], value=_widget_default("show_panel", True, checkbox=True), key="show_panel")

if active:
    if show_panel:
        col_graph, col_settings = st.columns([7, 3])
    else:
        col_graph = st.container()
        col_settings = None

    orders, visibles, labels, colors_sel, line_styles, abs_offsets, scales = [], [], [], [], [], [], []

    for _key, _value in (("palette_group_size", 0),
                         ("palette", DEFAULT_PALETTE), ("palette_reverse", False), ("palette_steps", 0),
                         ("palette_from", 1), ("palette_to", 0), ("palette_base_color", "#000000"),
                         ("palette_per_column", True)):
        st.session_state.setdefault(_key, _value)
    if st.session_state["palette"] not in PALETTES:
        st.session_state["palette"] = DEFAULT_PALETTE
    palette_defaults, palette_count = palette_plan()

    if show_panel and col_settings is not None:
        with col_settings:
            with st.container(height=700):

                st.markdown(ui("#### 色", "#### Colours"))
                st.selectbox(ui("色の組み合わせ", "Palette"), list(PALETTES), key="palette",
                    format_func=lambda key: PALETTE_NAMES[_lang_code][key], on_change=_apply_palette,
                    help=ui("グラフ描画appと同じ色の組み合わせです。選ぶと、表示中のスペクトルに表示順で色が付きます。"
                            "濃淡と viridis は、一番薄い色でも白地とのコントラストが 3:1 以上（細い線の目安）になる濃さから始まります。",
                            "The graph app's palettes. Choosing one colours the visible spectra in display order. "
                            "Shades and viridis start at a colour with at least 3:1 contrast against white (the guideline for thin lines)."))
                st.number_input(ui("グループの大きさ（0 = グループにしない）", "Group size (0 = no groups)"), min_value=0, max_value=MAX_SHADE_STEPS, step=1,
                    key="palette_group_size", on_change=_apply_palette,
                    help=ui("表示順に、この数ずつを 1 グループにして、グループごとに色（青・黄・朱…）を変え、グループの中は濃淡にします。"
                            "例：9 本で、同じ試料がふるいの粒径違いで 3 本ずつなら 3。1〜3 本目が青の濃淡、4〜6 本目が黄の濃淡、7〜9 本目が朱の濃淡になり、"
                            "同じ粒径は各グループで同じ濃さです。並びは「表示順」で決まります。",
                            "In display order, every this many spectra form a group: each group takes its own hue (blue, yellow, vermilion …) and its members the shades of it. "
                            "E.g. 3 for nine spectra of three samples in three sieve fractions: spectra 1–3 in blue shades, 4–6 in yellow, 7–9 in vermilion, "
                            "the same fraction equally deep in every group. The grouping follows the display order."))
                if palette_group_size():
                    st.session_state["palette_group_hues"] = palette_group_hues()
                    st.multiselect(ui("グループごとの色（選んだ順）", "Hue of each group (in the order chosen)"), [p for p in PALETTES if is_shade_palette(p) and p != "viridis"],
                        key="palette_group_hues", format_func=lambda key: PALETTE_NAMES[_lang_code][key], on_change=_apply_palette,
                        help=ui("1 グループ目から順に使います。グループの数より少なければ繰り返します。黄は白地で見えるように、濃い黄（金色〜黄土色）の範囲を使います。",
                                "Used from the first group on, repeating if there are more groups. Yellow uses its darker part (gold to ochre) so the lines stay visible on white."))
                    st.caption(ui("グループにしている間は、上の「色の組み合わせ」の代わりにこの色を使います。", "While grouping, these hues replace the palette chosen above."))
                _multi = panel_count() > 1 and not palette_group_size()
                if _multi:
                    st.checkbox(ui("列ごとに色の組み合わせを変える", "A palette for each column"), key="palette_per_column",
                        on_change=_apply_palette,
                        help=ui("オンにすると、列ごとに色の組み合わせ（濃淡など）を選べます（初期値は左から青・朱・緑・灰の濃淡）。"
                                "どの列でも、列の中で同じ番目のスペクトルは同じ濃さになります。オフでは上の「色の組み合わせ」を全列で使います。",
                                "Choose a palette (shades, for example) for each column (by default blue, vermilion, green and grey shades from the left). "
                                "The same position within every column gets the same depth. Off: the palette above for all columns."))
                    if st.session_state.get("palette_per_column", True):
                        for _c, _title in enumerate(panel_titles()):
                            _widget_default(f"palette_col_{_c + 1}", COLUMN_PALETTES[_c % len(COLUMN_PALETTES)])
                            st.selectbox(ui("列 {n} の色", "Column {n} palette").format(n=_c + 1)
                                         + (f" ({plain(_title)})" if _title.strip() else ""),
                                         list(PALETTES), key=f"palette_col_{_c + 1}",
                                         format_func=lambda key: PALETTE_NAMES[_lang_code][key], on_change=_apply_palette)
                elif panel_count() > 1:
                    st.caption(ui("グループにしている間は、列ではなくグループで色を付けます。", "While grouping, colours follow the groups, not the columns."))
                # With several columns the range counts positions within each column (the same position, the same depth).
                _n = max(len(g) for g in panel_groups(spectrum_display_order())) if _multi else len(active)
                if _n >= 2:
                    _lo, _hi = palette_range(_n)
                    st.session_state["_palette_range"] = (_lo, _hi)
                    st.slider(ui("色を付ける範囲（表示順）", "Coloured spectra (display order)"), min_value=1, max_value=_n,
                        step=1, key="_palette_range", on_change=_set_palette_range, args=(_n,),
                        help=ui("この範囲のスペクトルだけに色の組み合わせ（濃淡）を付けます。範囲外（基板や参照試料など）は「範囲外の色」（初期値は黒）になります。",
                                "Only these spectra take the palette (shades). Spectra outside the range, such as a substrate or a reference, take the outside colour (black by default)."))
                    if _multi:
                        _outside = _lo > 1 or _hi < _n
                        st.caption(ui("色の組み合わせ：各列の表示順 {lo}〜{hi} 番目（どの列でも同じ番目は同じ濃さ）",
                                      "Palette: positions {lo}–{hi} of each column in display order (the same position, the same depth in every column)")
                                   .format(lo=_lo, hi=_hi))
                    else:
                        _names = [plain(st.session_state.get(f"_val_lbl_{i}") or os.path.splitext(active[i].name)[0])
                                  for i in spectrum_display_order()]
                        _outside = _names[:_lo - 1] + _names[_hi:]
                        _shaded = _names[_lo - 1:_hi]
                        st.caption(ui("色の組み合わせ：", "Palette: ") + (f"{_shaded[0]} 〜 {_shaded[-1]}" if len(_shaded) > 1 else _shaded[0])
                                   + (ui("　／　範囲外：", "  /  outside: ") + "、".join(_outside) if _outside else ""))
                    if _outside:
                        st.color_picker(ui("範囲外の色", "Colour outside the range"), key="palette_base_color",
                                        on_change=_apply_palette,
                                        help=ui("範囲外のスペクトルの色です。", "Colour of the spectra outside the range."))
                st.checkbox(ui("濃淡（色の順）を逆に", "Reverse shades"), key="palette_reverse", on_change=_apply_palette,
                    help=ui("「…の濃淡」では 1 つ目のスペクトルが濃い色になります。ほかの組み合わせでは色の順が逆になります。",
                            "With shades, the first spectrum gets the dark one; other palettes reverse the order."))
                _pc1, _pc2 = st.columns([0.45, 0.55])
                _pc1.number_input(ui("濃淡の段数", "Shade steps"), min_value=0, max_value=MAX_SHADE_STEPS, step=1,
                    key="palette_steps", on_change=_apply_palette,
                    help=ui("0 はスペクトルの数で分けます。ほかの図と系列の数が違うときは、その図の系列の数を入れると同じ濃さになります（濃淡と viridis）。",
                            "0 splits the shades by the number of spectra. Enter the number of series of another figure to get its shades (shades and viridis)."))
                _pc2.markdown('<div style="height:1.75rem"></div>', unsafe_allow_html=True)
                _pc2.button(ui("色を当てはめ直す", "Re-apply"), on_click=_apply_palette, **FULL_WIDTH["button"],
                    help=ui("スペクトルごとに変えた色を戻すときや、表示順・表示を変えたあとに押します。",
                            "Restores the palette after changing single colours, the display order or visibility."))

                st.markdown(T["spectra_md"])
                for i, item in enumerate(active):
                    default_name = os.path.splitext(item.name)[0] if item.name == item.source else item.spectrum.name
                    default_hex = palette_defaults.get(f"sp_color_{i}", REFERENCE_COLORS[0])

                    with st.expander(f"**{i + 1}. {default_name}**", expanded=True):
                        order = st.number_input(T["display_order"], value=_widget_default(f"ord_{i}", i + 1, number=True), min_value=1, max_value=10000, key=f"ord_{i}")
                        visible = st.checkbox(T["show_cb"], value=_widget_default(f"vis_{i}", True, checkbox=True), key=f"vis_{i}")
                        label = label_input(key=f"lbl_{i}", default=default_name)
                        chosen_color = color_picker_popover(f"sp_color_{i}", default_hex, palette_count)
                        _widget_default(f"ls_{i}", "solid")
                        line_style = st.selectbox(T["line_style"], list(LINE_STYLES), key=f"ls_{i}",
                                                  format_func=lambda v: {"solid": ui("実線", "Solid"), "dashed": ui("破線", "Dashed"), "dotted": ui("点線", "Dotted"), "dashdot": ui("一点鎖線", "Dash-dot")}[v])
                        _widget_default(f"ymode_{i}", "auto")
                        _read_mode, _read_percent, _read_source = data_mode(item.spectrum, with_source=True)
                        _read_text = f"{'%' if _read_percent else ''}{_read_mode}"
                        st.selectbox(ui("値の種類", "Kind of values"), ["auto", "T%", "T", "A", "R%", "R", "KM", "LR"], key=f"ymode_{i}",
                                     format_func=lambda v, t=_read_text, src=_read_source: (
                                         ui(f"自動（{t}・{'見出し' if src == 'header' else '推定' if src in ('guessed', 'header_letter') else '入力設定'}）",
                                            f"Automatic ({t}, {'header' if src == 'header' else 'guessed' if src in ('guessed', 'header_letter') else 'input setting'})")
                                         if v == "auto" else {"T%": "%T", "T": ui("T（0〜1）", "T (0–1)"), "A": ui("吸光度", "Absorbance"),
                                                              "R%": "%R", "R": ui("R（0〜1）", "R (0–1)"), "KM": "F(R)",
                                                              "LR": ui("log(1/R)（反射を吸光度で表示）", "log(1/R) (reflectance shown as Abs)")}[v]),
                                     help=ui("このスペクトルだけ値の種類を指定します。見出しのないファイルで T と R が混ざるときや、推定が違うときに使います。",
                                             "Sets the kind of values for this spectrum only: for files without headers mixing T and R, or when the guess is wrong.")
                                          + ui("　log(1/R)：積分球の拡散反射を「Abs」で書き出したデータ。R = 10^(−値) で反射率・F(R) に換算します（透過の吸光度には使わないでください）。",
                                               " log(1/R): diffuse reflectance exported as 'Abs' from an integrating sphere; converted to R = 10^(−value) and F(R) (not for transmission absorbance)."))
                        if stack:
                            eoff_key = f"extra_offset_{i}"
                            if eoff_key not in st.session_state:
                                st.session_state[eoff_key] = 0.0
                            st.slider(T["offset_adj"], min_value=-5.0, max_value=15.0, step=0.05, key=eoff_key)
                            abs_offsets.append(0.0)
                            scales.append(1.0)
                        else:
                            _o1, _o2 = st.columns(2)
                            yoff = _o1.number_input(T["y_position"], value=_widget_default(f"yoff_{i}", 0.0, number=True), step=1.0, format="%g", key=f"yoff_{i}")
                            scale = _o2.number_input(T["scale"], min_value=0.001, max_value=1e6, value=_widget_default(f"scale_{i}", 1.0, number=True), step=0.1, format="%g", key=f"scale_{i}")
                            abs_offsets.append(float(yoff))
                            scales.append(float(scale))

                    orders.append(order)
                    visibles.append(visible)
                    labels.append(label)
                    colors_sel.append(chosen_color)
                    line_styles.append(line_style)
    else:
        for i, item in enumerate(active):
            key = f"sp_color_{i}"
            default_name = os.path.splitext(item.name)[0] if item.name == item.source else item.spectrum.name
            orders.append(st.session_state.get(f"ord_{i}", i + 1))
            visibles.append(st.session_state.get(f"vis_{i}", True))
            labels.append(st.session_state.get(f"_val_lbl_{i}", default_name))
            colors_sel.append(st.session_state.get(key, palette_defaults.get(key, REFERENCE_COLORS[0])))
            line_styles.append(st.session_state.get(f"ls_{i}", "solid"))
            if stack:
                st.session_state.setdefault(f"extra_offset_{i}", 0.0)
                abs_offsets.append(0.0)
                scales.append(1.0)
            else:
                abs_offsets.append(float(st.session_state.get(f"yoff_{i}", 0.0)))
                scales.append(float(st.session_state.get(f"scale_{i}", 1.0)))
    sort_idx = sorted(range(len(active)), key=lambda i: orders[i])

    # ===== 曲線の準備（切り出し → 平滑化 → 換算 → 正規化 → 配置） =====
    def convertible(mode, target):
        """Whether stored values of kind ``mode`` can be shown as ``target``."""
        if target == "as_measured":
            return True
        if target == "tauc":
            return mode in ("T", "A", "R", "KM", "LR")
        if target in ("T", "A"):
            return mode in ("T", "A")
        return mode in ("R", "KM", "LR")

    CONVERSION_TEXT = {
        ("T", "A"): ("T ≤ 0 の点は吸光度がありません", "points with T ≤ 0 have no absorbance"),
        ("R", "KM"): ("R ≤ 0 または R > 100 % の点は F(R) がありません", "points with R ≤ 0 or R > 100 % have no F(R)"),
        ("KM", "R"): ("F(R) < 0 の点は反射率がありません", "points with F(R) < 0 have no reflectance"),
        ("LR", "R"): ("値のない点", "points without a value"),
        ("LR", "KM"): ("log(1/R) < 0（R > 100 %）の点は F(R) がありません", "points with log(1/R) < 0 (R > 100 %) have no F(R)"),
    }

    def prepare_curves():
        """Curves in display order: displayed x, plotted y (NaN where a value does not exist: drawn as gaps) and what
        was done to get there, plus the spectra that cannot be shown as the chosen quantity.

        Order of processing: smoothing (stored values) → wavelength range → conversion → normalisation → offset/scale.
        A Tauc fit uses the converted values before normalisation (E_g does not depend on the normalisation);
        the fitted line is drawn through the same normalisation and offset as its curve.
        """
        curves, skipped = [], []
        cumulative = {}                       # stacking height reached in each column (one column: the usual stack)
        n_columns = panel_count()
        for i in sort_idx:
            if not visibles[i]:
                continue
            spectrum = active[i].spectrum
            mode, percent, source = spectrum_mode(i, spectrum, with_source=True)
            if not convertible(mode, y_mode):
                skipped.append((plain(labels[i]), mode))
                continue
            x_nm, y = spectrum.x, spectrum.y.astype(float)
            if smooth_on:
                y = smooth(y, int(smooth_window), int(smooth_order))
            mask = (x_nm >= x_min) & (x_nm <= x_max)
            x_nm, y = x_nm[mask], y[mask]
            if len(x_nm) < 2:
                continue
            conversion, invalid, clipped = None, np.zeros(len(x_nm), dtype=bool), np.zeros(len(x_nm), dtype=bool)
            if y_mode == "as_measured":
                x_disp, y_conv = x_from_nm(x_nm, x_unit), y
            elif y_mode == "tauc":
                target = "A" if mode in ("T", "A") else "KM"
                if mode != target:
                    conversion = (mode, target)
                    invalid = invalid_for_conversion(y, mode, percent, target)
                x_disp, y_conv, clipped = tauc_transform(x_nm, y, mode, percent, tauc_transition, details=True)
                order_e = np.argsort(EV_NM / x_nm, kind="stable")
                invalid = invalid[order_e]
                y = y[order_e]
                x_nm = EV_NM / x_disp
            else:
                if mode != y_mode:
                    conversion = (mode, y_mode)
                    invalid = invalid_for_conversion(y, mode, percent, y_mode)
                x_disp, y_conv = x_from_nm(x_nm, x_unit), convert_y(y, mode, percent, y_mode, y_percent)
            order = np.argsort(x_disp, kind="stable")
            x_disp, y_conv, x_nm, y_src = x_disp[order], y_conv[order], x_nm[order], y[order]
            invalid, clipped = invalid[order], clipped[order]
            invalid = invalid | ~np.isfinite(y_conv)
            y_conv = np.where(invalid, np.nan, y_conv)
            if not np.isfinite(y_conv).any():
                skipped.append((plain(labels[i]), ui("換算できる点がありません", "no convertible point")))
                continue
            affine = normalization_affine(x_nm, y_conv, normalize_mode, norm_window, norm_at)
            y_norm = affine["scale"] * y_conv + affine["shift"]
            fit = dependence = baseline = None
            max_absorbance = None
            if y_mode == "tauc" and tauc_fit_on:
                fit = line_fit(x_disp, y_conv, float(tauc_range[0]), float(tauc_range[1]))
                if fit["ok"]:
                    dependence = range_dependence(x_disp, y_conv, float(tauc_range[0]), float(tauc_range[1]))
                    if tauc_baseline and tauc_baseline_range is not None:
                        baseline = baseline_intersection(x_disp, y_conv, fit, float(tauc_baseline_range[0]), float(tauc_baseline_range[1]))
                elif tauc_baseline and tauc_baseline_range is not None:
                    baseline = baseline_intersection(x_disp, y_conv, fit, float(tauc_baseline_range[0]), float(tauc_baseline_range[1]))
                in_fit = (x_disp >= float(tauc_range[0])) & (x_disp <= float(tauc_range[1]))
                if mode in ("T", "A") and in_fit.any():
                    absorbance = convert_y(y_src[in_fit], mode, percent, "A")
                    max_absorbance = float(np.nanmax(absorbance)) if np.isfinite(absorbance).any() else None
            y_low, y_high = float(np.nanmin(y_norm)), float(np.nanmax(y_norm))
            span = max(y_high - y_low, 1e-12)
            column = spectrum_panel(i, n_columns)
            if stack:
                baseline_y = cumulative.get(column, 0.0) + float(st.session_state.get(f"extra_offset_{i}", 0.0)) * span - y_low
                pscale = 1.0
                cumulative[column] = cumulative.get(column, 0.0) + global_offset * span
            else:
                baseline_y = abs_offsets[i]
                pscale = scales[i]
                span *= scales[i]
                y_low *= scales[i]
            curves.append({"index": i, "x": x_disp, "x_nm": x_nm, "y": y_norm * pscale + baseline_y, "y_conv": y_conv,
                           "baseline": baseline_y, "span": span, "y_low": y_low, "scale": pscale, "affine": affine,
                           "mode": mode, "percent": percent, "source": source, "conversion": conversion, "invalid": invalid,
                           "clipped": clipped, "fit": fit if fit and fit["ok"] else None, "fit_attempt": fit,
                           "dependence": dependence, "bl": baseline, "max_absorbance": max_absorbance,
                           "n_range": int(mask.sum()), "column": column})
        return curves, skipped

    def to_plot(curve, raw):
        """A converted (unnormalised) value in the curve's plot coordinates."""
        affine = curve["affine"]
        return curve["scale"] * (affine["scale"] * raw + affine["shift"]) + curve["baseline"]

    curves, skipped = prepare_curves()
    unit_text = X_UNIT_TEXT[x_unit]

    # ===== 品質管理（QC） =====
    def processing_log(curve, spectrum):
        """What was done to one spectrum, in order: (Japanese, English) lines."""
        meta = spectrum.metadata
        log = [(f"読み込み: {meta.get('format', '')}、{meta.get('n_rows_read', len(spectrum.x))} 行 → {len(spectrum.x)} 点",
                f"read: {meta.get('format', '')}, {meta.get('n_rows_read', len(spectrum.x))} rows → {len(spectrum.x)} points")]
        if meta.get("x_unit", "nm") != "nm":
            log.append((f"横軸を {meta['x_unit']} から nm に換算", f"wavelengths converted from {meta['x_unit']} to nm"))
        mode, percent, source = curve["mode"], curve["percent"], curve["source"]
        source_text = {"header": ("見出し", "header"), "header_letter": ("1 文字の見出し（推定）", "single-letter header (guess)"),
                       "guessed": ("値から推定", "guessed from the values"), "input_default": ("入力設定", "input setting"),
                       "manual": ("手動", "set by hand")}.get(source, (source, source))
        log.append((f"値の種類: {'%' if percent else ''}{mode}（{source_text[0]}）", f"kind of values: {'%' if percent else ''}{mode} ({source_text[1]})"))
        if mode == "LR":
            log.append(("log(1/R) として扱い、R = 10^(−値) で反射率に戻す（透過の吸光度ではない）",
                        "read as log10(1/R): R = 10^(−value) (not a transmission absorbance)"))
        if smooth_on:
            log.append((f"Savitzky–Golay 平滑化（窓 {int(smooth_window)} 点、{int(smooth_order)} 次）を測定値に適用",
                        f"Savitzky–Golay smoothing (window {int(smooth_window)}, order {int(smooth_order)}) on the stored values"))
        log.append((f"波長範囲 {x_min:g}–{x_max:g} nm: {curve['n_range']} 点", f"wavelength range {x_min:g}–{x_max:g} nm: {curve['n_range']} points"))
        if y_mode == "tauc":
            log.append((f"Tauc 変換: (αhν)^(1/n)、{QC.TRANSITION_N.get(tauc_transition, '')}、α ∝ {'A' if mode in ('T', 'A') else 'F(R)'}",
                        f"Tauc transform: (αhν)^(1/n), {QC.TRANSITION_N.get(tauc_transition, '')}, α ∝ {'A' if mode in ('T', 'A') else 'F(R)'}"))
            if curve["clipped"].any():
                log.append((f"負の吸収 {int(curve['clipped'].sum())} 点を 0 として変換", f"{int(curve['clipped'].sum())} negative absorption values set to 0"))
        elif curve["conversion"]:
            log.append((f"換算: {curve['conversion'][0]} → {curve['conversion'][1]}", f"converted: {curve['conversion'][0]} → {curve['conversion'][1]}"))
        if curve["invalid"].any():
            log.append((f"換算できない {int(curve['invalid'].sum())} 点を欠損（線の切れ目）として表示", f"{int(curve['invalid'].sum())} points without a value shown as gaps"))
        affine = curve["affine"]
        if affine["requested"] != "none":
            factor = f"×{affine['scale']:.4g}" + (f" + {affine['shift']:.4g}" if affine["shift"] else "")
            log.append((f"正規化: {affine['applied']}（{factor}）" + (f"。指定 {affine['requested']} はできず: {affine['note']}" if affine["note"] else ""),
                        f"normalised: {affine['applied']} ({factor})" + (f"; {affine['requested']} not possible: {affine['note']}" if affine["note"] else "")))
        if stack:
            log.append((f"積み重ね: オフセット {curve['baseline']:.4g}", f"stacked: offset {curve['baseline']:.4g}"))
        elif curve["baseline"] or curve["scale"] != 1:
            log.append((f"Y位置 {curve['baseline']:g}、倍率 {curve['scale']:g}", f"Y position {curve['baseline']:g}, scale {curve['scale']:g}"))
        attempt = curve["fit_attempt"]
        if attempt is not None:
            log.append((f"直線当てはめ（最小二乗、重みなし）: {tauc_range[0]:.2f}–{tauc_range[1]:.2f} eV、{attempt['n']} 点、正規化前の値",
                        f"line fit (unweighted least squares): {tauc_range[0]:.2f}–{tauc_range[1]:.2f} eV, {attempt['n']} points, values before normalisation"))
        if curve["bl"] is not None and curve["bl"].get("baseline"):
            b = curve["bl"]["baseline"]
            log.append((f"ベースライン当てはめ: {b['e_low']:.2f}–{b['e_high']:.2f} eV、{b['n']} 点", f"baseline fit: {b['e_low']:.2f}–{b['e_high']:.2f} eV, {b['n']} points"))
        return log

    def build_qc():
        """QC groups for the visible spectra (also the ones that could not be drawn)."""
        groups = []
        by_index = {c["index"]: c for c in curves}
        for i in sort_idx:
            if not visibles[i]:
                continue
            spectrum = active[i].spectrum
            mode, percent, source = spectrum_mode(i, spectrum, with_source=True)
            group = QC.Group(plain(labels[i]), index=i)
            group.checks += QC.input_checks(spectrum.metadata, spectrum.x, spectrum.y, mode, percent, source, qc_thresholds, smooth_on)
            curve = by_index.get(i)
            if curve is None:
                group.checks.append(QC.Check("drawn", ("描画", "Drawn"), QC.FAIL, "", ("縦軸の量に換算できる", "convertible to the chosen quantity"),
                                             ("この縦軸の量には換算できないため描いていません（値は作っていません）",
                                              "cannot be shown as the chosen quantity; not drawn (no values made up)")))
                groups.append(group)
                continue
            if curve["conversion"] or y_mode == "tauc":
                text = CONVERSION_TEXT.get(curve["conversion"] or ("", ""), ("値のない点", "points without a value"))
                group.checks.append(QC.conversion_check(curve["x_nm"], curve["invalid"], text))
            norm = QC.normalization_check(curve["affine"])
            if norm:
                group.checks.append(norm)
            if y_mode == "tauc" and tauc_fit_on and curve["fit_attempt"] is not None:
                attempt = curve["fit_attempt"]
                in_fit = (curve["x"] >= float(tauc_range[0])) & (curve["x"] <= float(tauc_range[1]))
                group.checks += QC.tauc_checks(attempt, curve["dependence"], qc_thresholds,
                                               range_chosen=bool(st.session_state.get("tauc_range_set")), mode=curve["mode"],
                                               max_absorbance=curve["max_absorbance"], clipped_in_range=int((curve["clipped"] & in_fit).sum()),
                                               missing_in_range=int((curve["invalid"] & in_fit).sum()), transition=tauc_transition,
                                               baseline=curve["bl"], baseline_chosen=bool(st.session_state.get("tauc_baseline_set")))
            if show_indices and curve["mode"] in ("T", "A", "R", "KM", "LR"):
                group.checks += QC.index_checks(optical_indices(spectrum.x, spectrum.y, curve["mode"], curve["percent"], index_extra_bands))
            group.log = processing_log(curve, spectrum)
            groups.append(group)
        return groups

    qc_groups = build_qc()
    qc_overall = QC.worst([g.overall for g in qc_groups]) if qc_groups else QC.NOT_EVALUATED
    curve_status = {g.index: g.overall for g in qc_groups}       # by spectrum index: two spectra may share a label

    def _json_safe(value):
        if isinstance(value, float):
            return value if np.isfinite(value) else None
        if isinstance(value, (np.floating, np.integer)):
            return _json_safe(value.item())
        if isinstance(value, dict):
            return {k: _json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(v) for v in value]
        return value

    def plotted_csv() -> bytes:
        """The drawn numbers, long format; the first line names the overall QC verdict (diagnostic output stays distinguishable)."""
        rows = []
        for c in curves:
            for xd, xn, yc, yp in zip(c["x"], c["x_nm"], c["y_conv"], c["y"]):
                rows.append({"spectrum": plain(labels[c["index"]]), f"x ({unit_text})": xd, "wavelength (nm)": xn,
                             "converted value": "" if not np.isfinite(yc) else yc, "plotted value": "" if not np.isfinite(yp) else yp})
        header = f"# UV-Vis-NIR Maker {APP_VERSION}; QC overall: {qc_overall}; y: {plain(y_title)}; normalisation: {normalize_mode}\n"
        return (header + pd.DataFrame(rows).to_csv(index=False)).encode("utf-8-sig")

    def index_document() -> list:
        out = []
        for i in sort_idx:
            if not visibles[i]:
                continue
            spectrum = active[i].spectrum
            mode, percent = spectrum_mode(i, spectrum)
            if mode in ("T", "A", "R", "KM", "LR"):
                out.append({"spectrum": plain(labels[i]),
                            "method": "∫w(λ)y(λ)dλ / ∫w(λ)dλ on a 1 nm grid (linear interpolation), values before normalisation and offsets",
                            **optical_indices(spectrum.x, spectrum.y, mode, percent, index_extra_bands)})
        return out

    def analysis_document() -> dict:
        """Conditions, inputs (with checksums), per-spectrum processing, fits and QC, for traceability."""
        fits = []
        for c in curves:
            if c["fit_attempt"] is None:
                continue
            fits.append({"spectrum": plain(labels[c["index"]]), "range_eV": list(tauc_range), "transition": tauc_transition,
                         "method": "unweighted least squares on values before normalisation",
                         "fit": c["fit_attempt"], "range_dependence": c["dependence"], "baseline": c["bl"]})
        settings = clean_settings({k: v for k, v in st.session_state.items() if k in GLOBAL_KEYS or PATTERN_KEY.fullmatch(k)})
        return _json_safe({"app": provenance(), "created_at": datetime.now(timezone.utc).isoformat(),
                           "inputs": [{"file": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                                      for name, raw in st.session_state.get("_spectra_bytes", {}).items()],
                           "settings": settings, "qc_thresholds": qc_thresholds, "qc_overall": qc_overall,
                           "spectra": QC.as_document(qc_groups), "fits": fits, "indices": index_document() if show_indices else [],
                           "random_seed": "not used (no random numbers in the analysis)"})

    def legend_order(curves):
        """Stacked spectra from top to bottom; overlaid spectra (equal baselines) keep the display order."""
        return top_to_bottom([c["baseline"] for c in curves])

    def label_anchor(curve):
        """(x, y) of a sample label in display coordinates."""
        frac = label_offset_x / 100.0
        x_pos = x_lo + frac * (x_hi - x_lo) if label_side == "左" else x_hi - frac * (x_hi - x_lo)
        y_pos = curve["baseline"] + curve["y_low"] + label_offset_y * curve["span"]
        return x_pos, y_pos

    def fit_line(curve):
        """(x0, x1, y0, y1) of the extrapolated Tauc line in plot coordinates, from its zero crossing (or the baseline
        crossing, if lower) to a little past the fit range. The line is fitted to unnormalised values and drawn
        through the curve's normalisation and offset."""
        fit = curve["fit"]
        if not fit:
            return None
        x0 = fit["eg"]
        bl = curve["bl"]
        if bl and bl.get("ok"):
            x0 = min(x0, bl["eg"])
        x1 = min(x_hi, fit["e_high"] + 0.15 * (fit["e_high"] - fit["e_low"]))
        if x1 <= x0:
            return None
        return x0, x1, to_plot(curve, fit["slope"] * x0 + fit["intercept"]), to_plot(curve, fit["slope"] * x1 + fit["intercept"])

    def baseline_segment(curve):
        """(x0, x1, y0, y1) of the baseline line from its range to the crossing, or None."""
        bl = curve["bl"]
        if not (bl and bl.get("ok")):
            return None
        b = bl["baseline"]
        x0, x1 = b["e_low"], bl["eg"]
        return x0, x1, to_plot(curve, b["slope"] * x0 + b["intercept"]), to_plot(curve, b["slope"] * x1 + b["intercept"])

    def eg_shown(curve):
        """(E_g value, (x, y) of the point it refers to, method) for the figure label."""
        fit, bl = curve["fit"], curve["bl"]
        if tauc_eg_method == "baseline" and bl and bl.get("ok"):
            return bl["eg"], (bl["eg"], to_plot(curve, fit["slope"] * bl["eg"] + fit["intercept"])), "baseline"
        return fit["eg"], (fit["eg"], to_plot(curve, 0.0)), "axis"

    def eg_suffix(curve):
        """Results that did not pass QC are marked in the figure, so they are not taken for checked ones."""
        status = curve_status.get(curve["index"], QC.NOT_EVALUATED)
        return "" if status in (QC.PASS, QC.CAUTION) else f" (QC: {status})"

    def eg_label_anchor(segment, point=None):
        """Where the E_g text goes: right of the line's upper end (under the rising curve), or left of the E_g point near the right edge."""
        x0, x1, y0, y1 = segment
        if x1 < x_lo + 0.8 * (x_hi - x_lo):
            return x1, y1, "left", "center", (4, 0)
        px, py = point if point else (x0, y0)
        return px, py, "right", "bottom", (-3, 3)

    def mpl_legend_options():
        if legend_loc == "outside right":
            return dict(loc="center left", bbox_to_anchor=(1.01, 0.5))
        return dict(loc=legend_loc)

    # What the legend ended up with after fitting: its font size and the axes' right edge (figure fraction).
    legend_layout = {"font": legend_font_size, "right": plot_style["margin_right"]}

    def place_legend(fig, placements):
        """Draw the legends and, when asked, keep them inside the figure.

        ``placements`` is [(axes, handles)]: one legend for the single figure, one per column of panels, or one
        for all columns outside the last one on the right. Outside right: the axes' right edge moves left by the
        legend's width (down to 45 % of the figure for the axes), then the text shrinks. Inside: the text shrinks
        until every legend is no wider or taller than its axes. Sizes go down in 0.5 pt steps to 4 pt; all
        legends keep one size.
        """
        outside = legend_loc == "outside right"
        n_columns = len(fig_panels(fig))
        size = float(legend_font_size)
        while True:
            legends = []
            for ax, handles in placements:
                if ax.get_legend() is not None:
                    ax.get_legend().remove()
                legends.append(ax.legend(handles=handles, frameon=False, ncol=legend_ncol, fontsize=size,
                                         columnspacing=1.0, handlelength=1.6, handletextpad=0.5, labelspacing=0.3,
                                         borderaxespad=0.3, **mpl_legend_options()))
            apply_mpl_style(fig, plot_style)
            right = plot_style["margin_right"]
            if not legend_fit:
                break
            fig.canvas.draw()
            figure_box = fig.bbox
            if outside:
                box = legends[-1].get_window_extent()
                right = min(right, 1.0 - box.width / figure_box.width - 0.025)
                fits = right - plot_style["margin_left"] >= 0.45 and box.height <= 0.98 * figure_box.height
                right = max(right, plot_style["margin_left"] + 0.45)
                fig.subplots_adjust(right=right)
                if n_columns > 1:          # the columns keep their gap
                    fig.subplots_adjust(wspace=panel_wspace(n_columns, fig_width, plot_style["margin_left"], right, tick_font_size))
            else:
                fits = True
                for legend, (ax, _) in zip(legends, placements):
                    box, axes_box = legend.get_window_extent(), ax.get_window_extent()
                    fits = fits and box.width <= 0.98 * axes_box.width and box.height <= 0.98 * axes_box.height
            if fits or size <= 4.0:
                break
            size = max(4.0, size - 0.5)
        legend_layout.update(font=float(size), right=float(right))

    def fig_panels(fig):
        """The figure's columns of panels (its main axes, left to right; insets are not among them)."""
        return [ax for ax in fig.axes if getattr(ax, "_uvvis_panel", False)]

    def column_curves(c):
        return [curve for curve in curves if curve["column"] == c]

    # ===== 図の生成 =====
    @plt.rc_context()
    def build_figure(show_legend=show_legend):
        from matplotlib.ticker import MultipleLocator

        plt.rcParams.update({**font_rcparams(plot_style), "font.size": font_size, "axes.labelsize": font_size,
                             "xtick.labelsize": tick_font_size, "ytick.labelsize": tick_font_size,
                             "legend.fontsize": legend_font_size, "legend.title_fontsize": legend_font_size})
        major_len, minor_len = plot_style["tick_length"], plot_style["tick_length"] / 2
        direction = "in" if plot_style["tick_direction"] == "auto" else plot_style["tick_direction"]
        n_columns = panel_count()
        if n_columns == 1:
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            axes = [ax]
        else:
            # One column of panels per group of spectra; the columns share the y scale (tick labels on the first).
            fig, axes = plt.subplots(1, n_columns, figsize=(fig_width, fig_height), sharey=True,
                                     gridspec_kw=dict(wspace=panel_wspace(n_columns, fig_width, plot_style["margin_left"],
                                                                          plot_style["margin_right"], tick_font_size)))
            axes = list(axes)
        titles = panel_titles() if n_columns > 1 else [""]

        panels = []
        for c, ax in enumerate(axes):
            ax._uvvis_panel = True
            ax.xaxis.set_major_locator(MultipleLocator(major_tick))
            ax.tick_params(which="major", axis="both", length=major_len, direction=direction)
            if show_minor and minor_tick:
                ax.xaxis.set_minor_locator(MultipleLocator(minor_tick))
                ax.tick_params(which="minor", axis="both", length=minor_len, direction=direction)
            if not plot_style["axes_box"]:
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

            panel_curves = column_curves(c)
            prepared, legend_lines = [], []
            for curve in panel_curves:
                i = curve["index"]
                line, = ax.plot(curve["x"], curve["y"], color=colors_sel[i], linewidth=plot_style["line_width"],
                                linestyle=MPL_LINESTYLE[line_styles[i]], label=rich(labels[i]))
                legend_lines.append(line)
                finite = np.isfinite(curve["y"])          # the inset draws the finite points only
                prepared.append(PreparedCurve(rich(labels[i]), curve["x"][finite], curve["y"][finite], colors_sel[i], plot_style["line_width"]))
                if show_peaks:
                    pks = detect_peaks(curve["x_nm"], curve["y"], peak_prom, float(peak_distance), peak_kind)
                    if len(pks):
                        ax.plot(curve["x"][pks], curve["y"][pks], "v" if peak_kind == "max" else "^", color=colors_sel[i], markersize=4, linestyle="none")
                        for pk in pks:
                            ax.annotate(f"{curve['x'][pk]:.{int(peak_decimals)}f}", xy=(curve["x"][pk], curve["y"][pk]),
                                        xytext=(0, 6 if peak_kind == "max" else -6), textcoords="offset points",
                                        ha="center", va="bottom" if peak_kind == "max" else "top", fontsize=annotation_font_size,
                                        color=colors_sel[i], rotation=90 if peak_label_rotate else 0)
                segment = fit_line(curve)
                if segment:
                    x0, x1, y0, y1 = segment
                    ax.plot([x0, x1], [y0, y1], color=colors_sel[i], linewidth=plot_style["reference_line_width"], linestyle="--", zorder=4)
                    b_segment = baseline_segment(curve)
                    if b_segment:
                        bx0, bx1, by0, by1 = b_segment
                        ax.plot([bx0, bx1], [by0, by1], color=colors_sel[i], linewidth=plot_style["reference_line_width"], linestyle=":", zorder=4)
                    if show_eg:
                        eg_value, point, _method = eg_shown(curve)
                        ax_x, ax_y, ha, va, shift = eg_label_anchor(segment, point)
                        ax.annotate(f"$E_\\mathrm{{g}}$ = {eg_value:.2f} eV{eg_suffix(curve)}", xy=(ax_x, ax_y), xytext=shift, textcoords="offset points",
                                    ha=ha, va=va, fontsize=annotation_font_size, color=colors_sel[i],
                                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
            if show_side_labels:
                for curve in panel_curves:
                    i = curve["index"]
                    x_pos, y_pos = label_anchor(curve)
                    ax.text(x_pos, y_pos, rich(labels[i]), color=colors_sel[i], fontsize=label_fontsize,
                            ha="left" if label_side == "左" else "right", va="center",
                            bbox=dict(fc="white", ec="none", alpha=0.6, pad=1))
            ax.set_xlim(x_lo, x_hi)
            panels.append((ax, panel_curves, prepared, legend_lines))

        for c, ax in enumerate(axes):
            if yrange is not None:
                ax.set_ylim(yrange)
            elif curves:
                ys = np.concatenate([curve["y"] for curve in curves])      # all columns: one y scale
                low, high = float(np.nanmin(ys)), float(np.nanmax(ys))
                span = high - low if high > low else max(abs(high), 1.0)
                # Room for the peak labels above the maxima (or below the minima).
                pad_top = 0.12 if show_peaks and peak_kind == "max" else 0.04
                pad_bottom = 0.12 if show_peaks and peak_kind == "min" else 0.04
                ax.set_ylim(low - pad_bottom * span, high + pad_top * span)
            if y_major_tick and y_major_tick > 0:
                ax.yaxis.set_major_locator(MultipleLocator(y_major_tick))
            if not show_yticks:
                ax.set_yticks([])
            ax.set_xlabel(rich(x_title))
            if c == 0:
                ax.set_ylabel(rich(y_title))
            if titles[c]:
                ax.set_title(rich(titles[c]), fontsize=font_size, pad=4 + _label_height)
            add_mpl_bands(ax, bands, color=bands_color, alpha=bands_alpha, show_label=bands_label, font_size=marks_fontsize, rich=rich, x_range=(x_lo, x_hi))
            add_mpl_marks(ax, marks, color=marks_color, linestyle=MPL_LINESTYLE[marks_style], linewidth=plot_style["reference_line_width"],
                          label_mode=marks_label_mode, show_value=marks_show_value, decimals=marks_decimals, font_size=marks_fontsize,
                          rich=rich, x_range=(x_lo, x_hi))
        apply_mpl_style(fig, plot_style)
        if show_legend:
            placements = []
            for ax, panel_curves, _prepared, legend_lines in panels:
                ordered = [legend_lines[k] for k in legend_order(panel_curves)]
                ordered = [h for h in ordered if h.get_label() and not h.get_label().startswith("_")]
                if ordered:
                    placements.append((ax, ordered))
            if n_columns > 1 and legend_loc == "outside right" and placements:
                # One legend right of the last column: every name and colour once, column after column.
                seen, merged = set(), []
                for _ax, handles in placements:
                    for h in handles:
                        if (h.get_label(), h.get_color()) not in seen:
                            seen.add((h.get_label(), h.get_color()))
                            merged.append(h)
                placements = [(axes[-1], merged)]
            if placements:
                place_legend(fig, placements)
        if show_zoom and y_mode != "tauc" and x_min <= zoom_range[0] < zoom_range[1] <= x_max:
            for ax, _panel_curves, prepared, _lines in panels:
                add_mpl_zoom_inset(ax, prepared, range_in_unit(zoom_range[0], zoom_range[1], x_unit), location=zoom_location,
                                   font_size=annotation_font_size, unit_text=unit_text)
        return fig

    # ===== インタラクティブ Plotly プレビュー =====
    def build_plotly_figure(show_legend=show_legend):
        n_columns = panel_count()
        if n_columns == 1:
            pfig = go.Figure()
        else:
            plot_width = fig_width * (plot_style["margin_right"] - plot_style["margin_left"])
            pfig = make_subplots(rows=1, cols=n_columns, shared_yaxes=True,
                                 horizontal_spacing=min(0.2, panel_gap_inches(tick_font_size) / max(plot_width, 0.1)),
                                 subplot_titles=[mpl_to_plotly(t) for t in panel_titles()])
        family = css_font_stack(plot_style["font_family"])
        for annotation in pfig.layout.annotations:          # the column titles
            annotation.font = dict(size=font_size, color="black", family=family)

        def axes_of(c):
            return ("x", "y") if c == 0 else (f"x{c + 1}", f"y{c + 1}")

        def add(trace, c):
            if n_columns == 1:
                pfig.add_trace(trace)
            else:
                pfig.add_trace(trace, row=1, col=c + 1)

        panels, ranked, seen = [], [], set()
        for c in range(n_columns):
            xref, yref = axes_of(c)
            panel_curves = column_curves(c)
            prepared, legend_traces = [], []
            for curve in panel_curves:
                i = curve["index"]
                # One legend for all columns: a name and colour repeated in another column is listed once.
                name = mpl_to_plotly(labels[i])
                entry = (name, colors_sel[i])
                trace = go.Scatter(x=curve["x"], y=curve["y"], name=name,
                                   line=dict(color=colors_sel[i], width=plot_style["line_width"] * 4 / 3, dash=PLOTLY_DASH[line_styles[i]]),
                                   mode="lines", showlegend=show_legend and (n_columns == 1 or entry not in seen),
                                   hovertemplate=plain(labels[i]) + "<br>x=%{x:.4g} " + unit_text + "<br>y=%{y:.4g}<extra></extra>")
                if n_columns > 1:
                    trace.legendgroup = f"spectrum:{name}:{colors_sel[i]}"
                seen.add(entry)
                add(trace, c)
                legend_traces.append(len(pfig.data) - 1)
                finite = np.isfinite(curve["y"])
                prepared.append(PreparedCurve(name, curve["x"][finite], curve["y"][finite], colors_sel[i], plot_style["line_width"]))
                if show_peaks:
                    pks = detect_peaks(curve["x_nm"], curve["y"], peak_prom, float(peak_distance), peak_kind)
                    if len(pks):
                        add(go.Scatter(x=curve["x"][pks], y=curve["y"][pks], mode="markers+text",
                                       marker=dict(color=colors_sel[i], symbol="triangle-down" if peak_kind == "max" else "triangle-up", size=7),
                                       text=[f"{curve['x'][pk]:.{int(peak_decimals)}f}" for pk in pks],
                                       textposition="top center" if peak_kind == "max" else "bottom center",
                                       textfont=dict(size=annotation_font_size, color=colors_sel[i], family=family), showlegend=False, hoverinfo="skip"), c)
                segment = fit_line(curve)
                if segment:
                    x0, x1, y0, y1 = segment
                    add(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=colors_sel[i], width=plot_style["reference_line_width"] * 4 / 3, dash="dash"),
                                   showlegend=False, hovertemplate=f"E<sub>g</sub> = {curve['fit']['eg']:.3f} eV<extra></extra>"), c)
                    b_segment = baseline_segment(curve)
                    if b_segment:
                        bx0, bx1, by0, by1 = b_segment
                        add(go.Scatter(x=[bx0, bx1], y=[by0, by1], mode="lines", line=dict(color=colors_sel[i], width=plot_style["reference_line_width"] * 4 / 3, dash="dot"),
                                       showlegend=False, hovertemplate=f"E<sub>g</sub> (baseline) = {curve['bl']['eg']:.3f} eV<extra></extra>"), c)
                    if show_eg:
                        eg_value, point, _method = eg_shown(curve)
                        ax_x, ax_y, ha, va, shift = eg_label_anchor(segment, point)
                        annotation = dict(x=ax_x, y=ax_y, text=f"<i>E</i><sub>g</sub> = {eg_value:.2f} eV{eg_suffix(curve)}", showarrow=False,
                                          xanchor=ha, yanchor={"center": "middle", "bottom": "bottom"}[va], xshift=shift[0], yshift=shift[1],
                                          bgcolor="rgba(255,255,255,0.7)", font=dict(size=annotation_font_size, color=colors_sel[i], family=family))
                        if n_columns > 1:
                            annotation.update(xref=xref, yref=yref)
                        pfig.add_annotation(**annotation)
                if show_side_labels:
                    x_pos, y_pos = label_anchor(curve)
                    add(go.Scatter(x=[x_pos], y=[y_pos], mode="text", text=[name],
                                   textposition="middle right" if label_side == "左" else "middle left",
                                   textfont=dict(color=colors_sel[i], size=label_fontsize, family=family), showlegend=False, hoverinfo="skip"), c)
            # Legend from top to bottom as the spectra are placed, column after column.
            ranked.extend(legend_traces[k] for k in legend_order(panel_curves))
            panels.append((xref, yref, prepared))
        for rank, k in enumerate(ranked, start=1):
            pfig.data[k].legendrank = rank

        for xref, yref, _prepared in panels:
            extra = {} if n_columns == 1 else dict(xref=xref, yref=yref)
            add_plotly_bands(pfig, bands, color=bands_color, alpha=bands_alpha, show_label=bands_label, font_size=marks_fontsize,
                             to_html=mpl_to_plotly, x_range=(x_lo, x_hi), font_family=family, **extra)
            add_plotly_marks(pfig, marks, color=marks_color, dash=PLOTLY_DASH[marks_style], width=plot_style["reference_line_width"],
                             label_mode=marks_label_mode, show_value=marks_show_value, decimals=marks_decimals, font_size=marks_fontsize,
                             to_html=mpl_to_plotly, x_range=(x_lo, x_hi), font_family=family, **extra)
        tick_px = plot_style["tick_length"] * 4 / 3
        ticks = {"in": "inside", "out": "outside"}.get(plot_style["tick_direction"], "inside")
        minor_cfg = dict(ticks=ticks, dtick=minor_tick, ticklen=tick_px / 2, showgrid=False) if (show_minor and minor_tick) else {}
        pfig.update_xaxes(range=[x_lo, x_hi], dtick=major_tick, ticks=ticks, ticklen=tick_px, showline=True, linecolor="black",
                          mirror=plot_style["axes_box"], showgrid=False, zeroline=False, tickfont=dict(color="black", size=tick_font_size),
                          title_font=dict(color="black", size=font_size), minor=minor_cfg, title_text=mpl_to_plotly(x_title),
                          linewidth=plot_style["axes_line_width"] * 4 / 3)
        yaxis = dict(showticklabels=show_yticks, ticks=ticks if show_yticks else "", ticklen=tick_px, showline=True, linecolor="black",
                     mirror=plot_style["axes_box"], showgrid=False, zeroline=False, tickfont=dict(color="black", size=tick_font_size),
                     title_font=dict(color="black", size=font_size), title_text=mpl_to_plotly(y_title), linewidth=plot_style["axes_line_width"] * 4 / 3)
        if yrange is not None:
            yaxis.update(range=list(yrange), autorange=False)
        if y_major_tick and y_major_tick > 0:
            yaxis.update(dtick=y_major_tick)
        pfig.update_yaxes(**yaxis)
        for c in range(2, n_columns + 1):        # the y title and tick labels on the first column only; one y scale
            pfig.update_yaxes(title_text="", showticklabels=False, matches="y", row=1, col=c)
        legend_positions = {"upper right": (1.0, 1.0, "right", "top"), "upper left": (0.0, 1.0, "left", "top"),
                            "lower right": (1.0, 0.0, "right", "bottom"), "lower left": (0.0, 0.0, "left", "bottom"),
                            "center right": (1.0, 0.5, "right", "middle"), "center left": (0.0, 0.5, "left", "middle"),
                            "upper center": (0.5, 1.0, "center", "top"), "lower center": (0.5, 0.0, "center", "bottom"),
                            "outside right": (1.02, 1.0, "left", "top"), "best": (1.0, 1.0, "right", "top")}
        lx, ly, lxa, lya = legend_positions[legend_loc]
        pfig.update_layout(
            dragmode="zoom",
            font=dict(family=family, size=font_size, color="black"),
            height=max(320, min(1800, int(fig_height * 96))),
            plot_bgcolor="rgba(255,255,255,0)" if plot_style["transparent_background"] else "white",
            paper_bgcolor="rgba(255,255,255,0)" if plot_style["transparent_background"] else "white",
            showlegend=show_legend,
            legend=dict(x=lx, y=ly, xanchor=lxa, yanchor=lya, font=dict(color="black", size=legend_layout["font"])),
            margin=dict(l=int(fig_width * 96 * plot_style["margin_left"]),
                        r=int(fig_width * 96 * (1 - legend_layout["right"])),
                        t=int(fig_height * 96 * (1 - plot_style["margin_top"])),
                        b=int(fig_height * 96 * plot_style["margin_bottom"])),
        )
        if show_zoom and y_mode != "tauc" and x_min <= zoom_range[0] < zoom_range[1] <= x_max:
            for xref, yref, prepared in panels:
                extra = {} if n_columns == 1 else dict(parent_xaxis=xref, parent_yaxis=yref)
                add_plotly_zoom_inset(pfig, prepared, range_in_unit(zoom_range[0], zoom_range[1], x_unit), location=zoom_location,
                                      font_size=annotation_font_size, unit_text=unit_text, hover_unit=unit_text, **extra)
        return pfig

    # ===== 光学指標 =====
    def indices_table():
        rows = []
        for i in sort_idx:
            if not visibles[i]:
                continue
            spectrum = active[i].spectrum
            mode, percent = spectrum_mode(i, spectrum)
            if mode not in ("T", "A", "R", "KM", "LR"):
                continue
            result = optical_indices(spectrum.x, spectrum.y, mode, percent, index_extra_bands)
            quantity = result["quantity"]
            row = {ui("スペクトル", "Spectrum"): plain(labels[i]), ui("量", "Quantity"): quantity}
            for name in result["values"]:
                value, coverage = result["values"][name], result["coverage"][name]
                text = "—" if not np.isfinite(value) else f"{100 * value:.{int(indices_decimals)}f}" + ("" if coverage >= 0.98 else " *")
                row[f"{quantity}_{result['labels'][name]} (%)"] = text
            rows.append(row)
            details.append((plain(labels[i]), result))
        return rows

    def indices_detail_rows():
        """Per band: the wavelengths actually covered and points outside 0–100 % (for the CSV and the notes)."""
        out = []
        for name, result in details:
            q = result["quantity"]
            row = {"spectrum": name, "quantity": q}
            for band in result["values"]:
                value, covered, text = result["values"][band], result["covered"][band], result["labels"][band]
                row[f"{q}_{text} (%)"] = "" if not np.isfinite(value) else f"{100 * value:.6g}"
                row[f"{q}_{text} covered (nm)"] = "" if not covered else f"{covered[0]:g}-{covered[1]:g}"
                row[f"{q}_{text} coverage"] = f"{result['coverage'][band]:.3f}"
                row[f"{q}_{text} points outside 0-100 %"] = result["out_of_range"][band]
                if band not in WEIGHTED_BANDS:
                    row[f"{q}_{text} weighting"] = result["bands"][band]["weight"]
            out.append(row)
        return out

    details = []

    def markdown_table(rows):
        """A small table as Markdown (st.dataframe needs pyarrow, which not every PC has)."""
        if not rows:
            return ""
        headers = list(rows[0])
        escape = lambda v: str(v).replace("|", "\\|")
        lines = ["| " + " | ".join(escape(h) for h in headers) + " |", "|" + "|".join(" --- " for _ in headers) + "|"]
        lines += ["| " + " | ".join(escape(row.get(h, "")) for h in headers) + " |" for row in rows]
        return "\n".join(lines)

    # ===== 描画 & ダウンロード =====
    with col_graph:
        if skipped:
            st.warning(ui("縦軸の量に換算できないスペクトルは描いていません（透過率のデータは反射率に、反射率のデータは透過率にはできません）: ",
                          "Spectra that cannot be converted to the chosen quantity are not drawn (transmittance data cannot become reflectance, nor the reverse): ")
                       + ", ".join(f"{name} ({mode})" for name, mode in skipped))
            if y_mode in ("R", "KM") and any(mode == "A" for _name, mode in skipped):
                st.caption(ui("拡散反射（積分球）を吸光度「Abs」= log(1/R) で書き出したデータなら、右のスペクトル設定で「値の種類」を "
                              "log(1/R) にすると、R = 10^(−値) で反射率として描けます。透過測定の吸光度には使わないでください。",
                              "If these are diffuse-reflectance data exported as 'Abs' = log(1/R), set their kind of values to log(1/R) in the "
                              "spectrum settings: they are then drawn as R = 10^(−value). Do not use it for transmission absorbance."))
        interactive_tab, export_tab = st.tabs([T["interactive_preview"], T["export_preview"]])
        _sl = bool(show_legend)
        fig = build_figure(show_legend=_sl)          # first: the preview takes the fitted legend size and margin from it
        pfig = build_plotly_figure()
        # Exports re-apply the margins: keep the room made for a legend outside the axes.
        export_style = {**plot_style, "margin_right": legend_layout["right"]}
        with interactive_tab:
            st.caption(T["drag_zoom"])
            st.plotly_chart(pfig, **FULL_WIDTH["plotly_chart"], config={
                "scrollZoom": True,
                "modeBarButtonsToAdd": ["drawrect"],
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                "displaylogo": False,
            })

        png_bytes = export_figure(fig, "png", 150, style=export_style)
        pdf_bytes = export_figure(fig, "pdf", dpi_export, style=export_style)
        svg_bytes = export_figure(fig, "svg", dpi_export, style=export_style)
        # Bound the in-memory raster canvas for the shared web and PC editions.
        _raster_ok = fig_width * fig_height * dpi_export ** 2 <= 36_000_000
        png_export_bytes = export_figure(fig, "png", dpi_export, style=export_style) if _raster_ok else None
        tiff_bytes = export_figure(fig, "tiff", dpi_export, style=export_style) if _raster_ok else None
        plt.close(fig)

        with export_tab:
            st.image(png_bytes, **FULL_WIDTH_IMAGE)
            st.caption(T["export_preview_caption"].format(width=inches_to_mm(fig_width), height=inches_to_mm(fig_height), dpi=dpi_export))
            st.caption(ui("軸や文字が端で切れる場合は、余白または文字サイズを調整してください。", "If text or axes are clipped, adjust the margins or font sizes."))

        # The ticks are not the physical quantity once curves are normalised, offset or scaled.
        _moved = normalize_mode != "none" or (stack and (global_offset > 0 or any(st.session_state.get(f"extra_offset_{c['index']}", 0.0) for c in curves))) \
            or (not stack and any(c["baseline"] or c["scale"] != 1 for c in curves))
        if _moved and show_yticks and curves:
            st.caption(ui("縦軸の目盛りは、正規化・オフセット・倍率を掛けたあとの値です。そのまま物理量としては読めません（軸ラベルは変えていません）。",
                          "The y ticks show values after normalisation, offsets and scaling; they are not the physical quantity as such (the axis title is unchanged)."))

        if y_mode == "tauc" and tauc_fit_on:
            _fit_rows = []
            for c in curves:
                attempt, dep, bl = c["fit_attempt"], c["dependence"], c["bl"]
                ok = bool(attempt and attempt.get("ok"))
                row = {ui("スペクトル", "Spectrum"): plain(labels[c["index"]]),
                       "E_g (eV)": f"{attempt['eg']:.3f}" if ok else "—",
                       ui("標準誤差 (eV)", "SE (eV)"): f"±{attempt['se_eg']:.3f}" if ok else "—",
                       "ΔE_g (eV)": f"{dep['delta']:.3f}" if ok and dep and np.isfinite(dep["delta"]) else "—",
                       "R²": f"{attempt['r2']:.4f}" if ok else "—",
                       ui("点数", "Points"): attempt["n"] if attempt else 0}
                if tauc_baseline:
                    row[ui("E_g ベースライン交点 (eV)", "E_g baseline crossing (eV)")] = f"{bl['eg']:.3f}" if bl and bl.get("ok") else "—"
                _status = curve_status.get(c["index"], QC.NOT_EVALUATED)
                row["QC"] = f"{QC.ICONS[_status]} {_status}"
                _fit_rows.append(row)
            if _fit_rows:
                st.caption(ui(f"Tauc 直線の当てはめ（{tauc_range[0]:.2f}〜{tauc_range[1]:.2f} eV、正規化前の値に最小二乗）。標準誤差は参考値（下限の目安）、"
                              "ΔE_g は範囲の両端を幅の ±10 % 動かしたときの E_g の変化です。R² が高くても E_g が正しいとは限りません。"
                              "「—」は当てはめができなかったもので、値は出していません。",
                              f"Tauc line fit ({tauc_range[0]:.2f}–{tauc_range[1]:.2f} eV, least squares on values before normalisation). The SE is a reference "
                              "value (a lower bound); ΔE_g is the change of E_g when each end of the range moves by ±10 % of its width. A high R² does not make E_g right. "
                              "'—': no fit, and no value is given."))
                st.markdown(markdown_table(_fit_rows))
        if show_indices:
            _rows = indices_table()
            if _rows:
                _frame = pd.DataFrame(indices_detail_rows())
                st.markdown(markdown_table(_rows))
                st.caption(ui("T_lum = ∫ȳ(λ)T(λ)dλ / ∫ȳ(λ)dλ（380〜780 nm）、T_sol = ∫φ(λ)T(λ)dλ / ∫φ(λ)dλ（AM1.5G、300〜2500 nm）。* はデータがその帯域の一部しか覆っていない値（覆う部分だけの平均）です。"
                              "ISO 9050 / JIS R 3106 の値ではありません。"
                              + (f"{avg_low:g}–{avg_high:g} は指定範囲の平均（" + {"none": "重みなし：∫R(λ)dλ / 幅", "photopic": "ȳ(λ) で重み付け", "am15g": "AM1.5G で重み付け"}[avg_weight] + "）。" if avg_on else ""),
                              "T_lum = ∫ȳ(λ)T(λ)dλ / ∫ȳ(λ)dλ (380–780 nm), T_sol = ∫φ(λ)T(λ)dλ / ∫φ(λ)dλ (AM1.5G, 300–2500 nm). * marks a band the data covers only in part (average over the covered part). "
                              "Not ISO 9050 / JIS R 3106 values."
                              + (f" {avg_low:g}–{avg_high:g}: average over the chosen range (" + {"none": "unweighted: ∫R(λ)dλ / width", "photopic": "weighted by ȳ(λ)", "am15g": "weighted by AM1.5G"}[avg_weight] + ")." if avg_on else "")))
                _notes = []
                for _name, _result in details:
                    for _band in _result["values"]:
                        _cov, _out = _result["covered"][_band], _result["out_of_range"][_band]
                        if _cov and (_result["coverage"][_band] < 0.98 or _out):
                            _q, _bl = _result["quantity"], _result["labels"][_band]
                            _notes.append(ui(f"{_name}: {_q}_{_bl} は {_cov[0]:g}–{_cov[1]:g} nm の平均" + (f"、0〜100 % 外の点 {_out} 点を含む" if _out else ""),
                                             f"{_name}: {_q}_{_bl} averages {_cov[0]:g}–{_cov[1]:g} nm" + (f", including {_out} points outside 0–100 %" if _out else "")))
                if _notes:
                    st.caption(" / ".join(_notes))
                st.download_button(ui("📥 指標を CSV で保存", "📥 Save the indices as CSV"), _frame.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="optical_indices.csv", mime="text/csv", **FULL_WIDTH["download_button"])
            else:
                st.info(ui("指標を計算できるのは、透過率・吸光度・反射率・F(R) と分かっているスペクトルです。", "Indices need spectra known to be transmittance, absorbance, reflectance or F(R)."))

        # QC report: folded, with the overall verdict in its title
        with st.expander(f"{QC.ICONS[qc_overall]} QC Report — {qc_overall}", expanded=False):
            st.caption(ui("PASS：基準を満たす／CAUTION：軽微な注意／WARNING：使う前に確認・再解析／FAIL：解析できない・基準を満たさない／NOT EVALUATED：評価できない・未評価。"
                          "総合は最も悪い項目で決まり、良い項目で相殺しません。必須項目が未評価なら PASS にはなりません。"
                          "プログラムが動いたことと、解析結果が科学的に妥当であることは別です。",
                          "PASS: meets the criterion / CAUTION: minor point / WARNING: check or re-analyse before use / FAIL: analysis failed or misses the criterion / "
                          "NOT EVALUATED: could not be or was not evaluated. The overall verdict is the worst item; good items never offset bad ones, and a required "
                          "item left unevaluated keeps it from PASS. A program that ran is not the same as a valid result."))
            for group in qc_groups:
                st.markdown(f"**{QC.ICONS[group.overall]} {group.name} — {group.overall}**")
                shown = [{ui("項目", "Item"): r["item"],
                          ui("判定", "Verdict"): f"{QC.ICONS[r['status']]} {r['status']}" + ("" if r["required"] else ui("（参考）", " (ref.)")),
                          ui("値", "Value"): r["value"], ui("基準", "Criterion"): r["criterion"],
                          ui("理由・場所", "Reason / where"): (r["reason"] + (f" [{r['location']}]" if r["location"] else ""))}
                         for r in QC.as_records([group], _lang_code)]
                st.markdown(markdown_table(shown))
                if group.log:
                    st.caption(ui("実施した処理（順に）: ", "Processing, in order: ") + " → ".join(entry[0 if _lang_code == "ja" else 1] for entry in group.log))
            _todo = []
            for group in qc_groups:
                for check in group.checks:
                    if check.status in (QC.FAIL, QC.WARNING) or (check.status == QC.NOT_EVALUATED and check.required):
                        _record = check.text(_lang_code)
                        _todo.append(f"- {group.name}: **{_record['item']}** — {_record['reason'] or _record['criterion']}")
            if _todo:
                st.markdown(ui("**確認が必要な事項**", "**To check**") + "\n" + "\n".join(dict.fromkeys(_todo)))
            _assumptions = sorted({check.text(_lang_code)["item"] for group in qc_groups for check in group.checks
                                   if check.status == QC.NOT_EVALUATED and not check.required})
            if _assumptions:
                st.caption(ui("未評価の項目・前提（判定に含めていません）: ", "Not evaluated (not part of the verdict): ") + ", ".join(_assumptions))
            st.download_button(ui("📥 QC を CSV で保存", "📥 Save the QC as CSV"),
                               pd.DataFrame(QC.as_records(qc_groups, _lang_code)).to_csv(index=False).encode("utf-8-sig"),
                               file_name="uvvisnir_qc.csv", mime="text/csv", **FULL_WIDTH["download_button"])
            st.download_button(ui("📥 解析条件と QC を JSON で保存", "📥 Save conditions and QC as JSON"),
                               json.dumps(analysis_document(), ensure_ascii=False, indent=1, default=str).encode("utf-8"),
                               file_name="uvvisnir_analysis.json", mime="application/json", **FULL_WIDTH["download_button"])
        if qc_overall in (QC.WARNING, QC.FAIL):
            st.warning(ui(f"QC: {qc_overall}。結果を使う前に「QC Report」を確認してください。", f"QC: {qc_overall}. Check the QC Report before using the results."))

        st.sidebar.download_button(ui("📥 描いた数値を CSV で保存", "📥 Save the plotted values as CSV"), plotted_csv(),
                                   file_name="uvvisnir_plotted_values.csv", mime="text/csv", **FULL_WIDTH["download_button"],
                                   help=ui("図に描いた値（換算・正規化・オフセット後）と、正規化前の換算値・波長を、スペクトルごとに並べます。先頭行に QC の総合判定を書きます。",
                                           "The plotted values (after conversion, normalisation and offsets), the converted values before normalisation and the wavelengths, per spectrum. The first line carries the overall QC verdict."))
        st.sidebar.download_button(ui("📥 PDF として保存", "📥 Save as PDF"), data=pdf_bytes, file_name="uvvisnir_result.pdf", mime="application/pdf", **FULL_WIDTH["download_button"])
        st.sidebar.download_button(ui("📥 SVG として保存", "📥 Save as SVG"), data=svg_bytes, file_name="uvvisnir_result.svg", mime="image/svg+xml", **FULL_WIDTH["download_button"])
        if not _raster_ok:
            st.sidebar.warning(ui("PNG / TIFFは3,600万画素までです。図の寸法またはDPIを下げてください。PDF / SVGは保存できます。", "For PNG / TIFF, reduce the dimensions or DPI to stay within 36 megapixels. PDF / SVG are available."))
        if _raster_ok:
            st.sidebar.download_button(T["save_tiff"].format(dpi=dpi_export), data=tiff_bytes, file_name="uvvisnir_result.tiff", mime="image/tiff",
                                       key=f"dl_tiff_{_sl}_{dpi_export}", **FULL_WIDTH["download_button"])
            st.sidebar.download_button(T["save_png"].format(dpi=dpi_export), data=png_export_bytes, file_name="uvvisnir_result.png", mime="image/png",
                                       key=f"dl_png_{_sl}", **FULL_WIDTH["download_button"])
        st.sidebar.divider()

else:
    st.info(T["upload_prompt"])

if st.session_state.get("_spectra_bytes"):
    try:
        _project_bytes = build_session_json()
        st.sidebar.download_button(T["save_session"], data=_project_bytes, file_name="uvvisnir_project.json",
                                   mime="application/json", **FULL_WIDTH["download_button"])
        if LOCAL_DATA_DIR:
            try:
                _fingerprint = project_fingerprint(_project_bytes)
                if _fingerprint != st.session_state.get("_autosave_fingerprint"):
                    atomic_save(LOCAL_DATA_DIR / "autosave.json", _project_bytes)
                    st.session_state["_autosave_fingerprint"] = _fingerprint
                    st.session_state["_autosave_time"] = datetime.now().astimezone().strftime("%H:%M:%S")
                autosave_status.caption(T["autosaved"].format(time=st.session_state.get("_autosave_time", "")))
            except (OSError, ProjectError) as _error:
                autosave_status.warning(T["autosave_error"] + str(_error))
    except ProjectError as _error:
        autosave_status.warning(T["project_save_error"] + str(_error))

st.sidebar.divider()
try:
    from build_bundle import create_bundle_bytes
    st.sidebar.download_button(T["download_desktop"], data=create_bundle_bytes(), file_name="UV-Vis-NIR-Maker-PC.zip",
                               mime="application/zip", **FULL_WIDTH["download_button"])
    st.sidebar.caption(T["desktop_help"])
except (ImportError, FileNotFoundError):
    pass

# ===== 書式のショートカット（グラフ描画appと同じ） =====
# 入力欄の文字を選んで Ctrl+I（斜体）・Ctrl+B（太字）・Ctrl+,（下付き）・Ctrl+.（上付き）。Word の Ctrl+= / Ctrl+Shift+= も。
_SHORTCUTS_HTML = """<script>
(function () {
  const P = window.parent;
  if (!P || !P.document) return;
  const handler = function (e) {
    const el = e.target;
    if (!el || !(el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && (el.type === 'text' || !el.type)))) return;
    if (el.getAttribute('role') === 'combobox' || (el.closest && el.closest('[data-baseweb="select"]'))) return;
    if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
    const k = e.key;
    let open = null, close = null;
    if (k === 'i' || k === 'I') { open = '<i>'; close = '</i>'; }
    else if (k === 'b' || k === 'B') { open = '<b>'; close = '</b>'; }
    else if (k === ',' || k === '=') { open = '_{'; close = '}'; }
    else if (k === '.' || k === '+') { open = '^{'; close = '}'; }
    if (!open) return;
    e.preventDefault();
    e.stopPropagation();
    const v = el.value || '';
    const a = (el.selectionStart == null) ? v.length : el.selectionStart;
    const b = (el.selectionEnd == null) ? a : el.selectionEnd;
    const nv = v.slice(0, a) + open + v.slice(a, b) + close + v.slice(b);
    const proto = el.tagName === 'TEXTAREA' ? P.HTMLTextAreaElement.prototype : P.HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, nv);
    el.dispatchEvent(new P.Event('input', { bubbles: true }));
    el.setSelectionRange(a + open.length, b + open.length);
  };
  if (P.__uvvisMakerKeys) P.document.removeEventListener('keydown', P.__uvvisMakerKeys, true);
  P.__uvvisMakerKeys = handler;
  P.document.addEventListener('keydown', handler, true);
})();
</script>"""
if hasattr(st, "iframe"):     # newer Streamlit, where components.html is being removed
    st.iframe(_SHORTCUTS_HTML, height="content")
else:                         # Streamlit 1.32 and other versions before st.iframe
    import streamlit.components.v1 as components
    components.html(_SHORTCUTS_HTML, height=0)
