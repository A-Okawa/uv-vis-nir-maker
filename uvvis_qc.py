"""Quality checks for UV-Vis-NIR Maker: what was read, what was done to it, and how far the analyses can be trusted.

Every check has one of five outcomes:

- PASS            the criterion is met
- CAUTION         a minor point to be aware of
- WARNING         check (or re-analyse) before using the result
- FAIL            the analysis did not work or misses its criterion
- NOT EVALUATED   the item could not be or was not evaluated

A group's overall outcome is the worst one: FAIL > WARNING > NOT EVALUATED (of a required item) > CAUTION > PASS.
A good item never offsets a bad one, and a required item that was not evaluated keeps the result from PASS.
Items marked ``required=False`` are reference values or untestable assumptions; they are listed but do not
change the overall outcome. Thresholds marked ``provisional`` have no established value: they are starting
points that the person can change in the app.

The running program and a valid analysis are different things: a fit that "succeeds" numerically can still
be WARNING or FAIL here.

Texts are (Japanese, English) pairs; the app shows the one of the screen language.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
from typing import Sequence

import numpy as np

PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED = "PASS", "CAUTION", "WARNING", "FAIL", "NOT EVALUATED"
STATUSES = (PASS, CAUTION, WARNING, FAIL, NOT_EVALUATED)
ICONS = {PASS: "✅", CAUTION: "🟡", WARNING: "🟠", FAIL: "🔴", NOT_EVALUATED: "⚪"}

# Provisional thresholds (no established values for these; the app lets the person change them).
DEFAULT_THRESHOLDS = {
    "min_points": 10,          # points per spectrum below which a spectrum is flagged
    "fit_min_points": 10,      # points in the Tauc fit range below which the fit is flagged
    "eg_shift_caution": 0.05,  # eV: change of E_g when the fit range ends move by ±10 % of its width
    "eg_shift_warning": 0.10,  # eV
    "curvature_pct": 2.0,      # % of the line's rise: quadratic component of the fit residuals
    "extrapolation": 1.0,      # extrapolated distance to E_g, in widths of the fit range
    "abs_max": 3.0,            # absorbance in the fit range above which stray light bends the edge
}
THRESHOLD_LIMITS = {
    "min_points": (2, 100000), "fit_min_points": (3, 100000), "eg_shift_caution": (0.0, 5.0),
    "eg_shift_warning": (0.0, 5.0), "curvature_pct": (0.0, 100.0), "extrapolation": (0.0, 100.0), "abs_max": (0.1, 10.0),
}


def thresholds_from(settings: dict | None) -> dict:
    """The thresholds in ``settings`` (keys 'qc_<name>'), falling back to the provisional defaults."""
    out = dict(DEFAULT_THRESHOLDS)
    for key, default in DEFAULT_THRESHOLDS.items():
        value = (settings or {}).get(f"qc_{key}")
        low, high = THRESHOLD_LIMITS[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high:
            out[key] = type(default)(value)
    return out


@dataclass
class Check:
    key: str
    item: tuple[str, str]
    status: str
    value: str = ""
    criterion: tuple[str, str] = ("", "")
    reason: tuple[str, str] = ("", "")
    required: bool = True
    provisional: bool = False
    location: str = ""

    def text(self, lang: str) -> dict:
        k = 0 if lang == "ja" else 1
        return {"key": self.key, "item": self.item[k], "status": self.status, "value": self.value,
                "criterion": self.criterion[k] + ((" （暫定）" if k == 0 else " (provisional)") if self.provisional and self.criterion[k] else ""),
                "reason": self.reason[k], "location": self.location, "required": self.required}


@dataclass
class Group:
    """Checks of one spectrum (or one analysis), its processing log and the assumptions that cannot be tested."""
    name: str
    checks: list[Check] = field(default_factory=list)
    log: list[tuple[str, str]] = field(default_factory=list)
    index: int | None = None          # the spectrum's position in the app (labels need not be unique)

    @property
    def overall(self) -> str:
        return overall(self.checks)


def overall(checks: Sequence[Check]) -> str:
    statuses = [c.status for c in checks if c.required or c.status in (CAUTION, WARNING, FAIL)]
    if not statuses:
        return NOT_EVALUATED
    if FAIL in statuses:
        return FAIL
    if WARNING in statuses:
        return WARNING
    if NOT_EVALUATED in statuses:
        return NOT_EVALUATED
    if CAUTION in statuses:
        return CAUTION
    return PASS


def worst(statuses: Sequence[str]) -> str:
    for status in (FAIL, WARNING, NOT_EVALUATED, CAUTION, PASS):
        if status in statuses:
            return status
    return NOT_EVALUATED


# ------------------------------------------------------------------------------------------ helpers
def ranges_text(x: np.ndarray, mask: np.ndarray, unit: str = "nm", limit: int = 6) -> str:
    """Contiguous runs of the flagged points as '300–395 nm (20), 812 nm (1)'; at most ``limit`` runs listed."""
    x, mask = np.asarray(x, dtype=float), np.asarray(mask, dtype=bool)
    if not mask.any():
        return ""
    order = np.argsort(x, kind="stable")
    xs, ms = x[order], mask[order]
    runs, start = [], None
    for k, flagged in enumerate(ms):
        if flagged and start is None:
            start = k
        if start is not None and (not flagged or k == len(ms) - 1):
            stop = k if flagged else k - 1
            runs.append((xs[start], xs[stop], stop - start + 1))
            start = None
    parts = [f"{a:g} {unit} (1)" if n == 1 else f"{a:g}–{b:g} {unit} ({n})" for a, b, n in runs[:limit]]
    if len(runs) > limit:
        parts.append(f"… +{len(runs) - limit}")
    return ", ".join(parts)


def lines_text(lines: Sequence[int], limit: int = 8) -> str:
    lines = list(lines)
    shown = ", ".join(str(n) for n in lines[:limit])
    return shown + (f" … (+{len(lines) - limit})" if len(lines) > limit else "")


def _fmt(value: float, digits: int = 3) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:.{digits}g}"


# ------------------------------------------------------------------------------------------ input data
MODE_TEXT = {"T": ("透過率", "transmittance"), "A": ("吸光度", "absorbance"), "R": ("反射率", "reflectance"),
             "KM": ("F(R)", "F(R)"), "LR": ("log(1/R)（反射率）", "log(1/R) (reflectance)"), "unknown": ("不明", "unknown")}


def input_checks(meta: dict, x_nm: np.ndarray, y: np.ndarray, mode: str, percent: bool, source: str,
                 thresholds: dict, smoothing: bool) -> list[Check]:
    """Checks of one spectrum as read: points, dropped and duplicated rows, spacing, the kind of values, their range."""
    checks: list[Check] = []
    x_nm, y = np.asarray(x_nm, dtype=float), np.asarray(y, dtype=float)
    n = len(x_nm)
    fmt = meta.get("format", "")
    read = meta.get("n_rows_read", n)
    checks.append(Check("points", ("データ点数", "Data points"), CAUTION if n < thresholds["min_points"] else PASS,
                        f"{n}" + (f" / {read}" if read != n else ""),
                        (f"{thresholds['min_points']} 点以上", f"at least {thresholds['min_points']}"),
                        (("点数が少なく、形や指標の信頼性が低い", "few points; shapes and indices are uncertain")
                         if n < thresholds["min_points"] else (f"読み込み形式: {fmt}", f"read as: {fmt}")),
                        provisional=True))
    dropped = meta.get("dropped_nonfinite") or []
    dropped_count = meta.get("dropped_nonfinite_count", len(dropped))
    if dropped_count:
        checks.append(Check("missing", ("欠損値（空欄・NaN・Inf）", "Missing values (empty, NaN, Inf)"), CAUTION, f"{dropped_count}",
                            ("0 行", "0 rows"), ("この行は読み込んでいません（補間はしていません）", "these rows are left out (not interpolated)"),
                            location=(f"行 {lines_text(dropped)}" if dropped else "")))
    else:
        checks.append(Check("missing", ("欠損値（空欄・NaN・Inf）", "Missing values (empty, NaN, Inf)"), PASS, "0", ("0 行", "0 rows")))
    nonpositive = meta.get("dropped_nonpositive_x") or []
    if meta.get("dropped_nonpositive_x_count", len(nonpositive)):
        checks.append(Check("nonpositive_x", ("0 以下の波長", "Wavelengths ≤ 0"), CAUTION, f"{meta.get('dropped_nonpositive_x_count', len(nonpositive))}",
                            ("0 行", "0 rows"), ("波長として成り立たないので読み込んでいません", "not physical wavelengths; left out"),
                            location=(f"行 {lines_text(nonpositive)}" if nonpositive else "")))
    duplicates = meta.get("duplicate_x") or []
    checks.append(Check("duplicates", ("重複する波長", "Duplicated wavelengths"), CAUTION if duplicates else PASS,
                        f"{meta.get('duplicate_x_extra', 0)}", ("0 点", "0 points"),
                        (("同じ波長に複数の値があります。両方とも残しています（検出器・光源の切替点などで起こります）",
                          "several values at one wavelength; all kept (happens at detector or lamp changes)") if duplicates else ("", "")),
                        location=", ".join(f"{v:g} nm" for v in duplicates[:8]) + (" …" if len(duplicates) > 8 else "")))
    broken = meta.get("broken_rows") or []
    if broken:
        where = "; ".join(f"行 {line}: '{text}'" for line, text in broken[:4])
        checks.append(Check("broken_rows", ("数値でない行で分割", "Split at a non-numeric row"), WARNING, f"{len(broken)}",
                            ("0 行", "0 rows"),
                            ("ファイルの途中に数値でない行があり、ここでデータが別のスペクトルに分かれて読まれています。元ファイルを確認してください",
                             "a non-numeric row in the middle of the data splits it into separate spectra here; check the file"),
                            location=where))
    skipped = meta.get("skipped_sheets") or []
    if skipped:
        checks.append(Check("skipped_sheets", ("読めなかったシート", "Sheets not read"), CAUTION, f"{len(skipped)}", ("0", "0"),
                            ("波長と値の表が見つからなかったシートです", "no table of wavelengths and values was found on these sheets"),
                            location=", ".join(skipped)))
    # spacing
    step_min, step_max, step_median = meta.get("step_min"), meta.get("step_max"), meta.get("step_median")
    if step_min and step_max and step_median:
        uniform = step_max <= 1.05 * step_min
        gap = step_max > 5 * step_median
        value = f"{step_median:g} nm" if uniform else f"{step_min:g}–{step_max:g} nm"
        if not uniform and smoothing:
            status, reason = WARNING, ("Savitzky–Golay 平滑化は等間隔を前提にしています。不等間隔のデータを平滑化しています",
                                       "Savitzky–Golay smoothing assumes even spacing; this spectrum is unevenly spaced")
        elif gap:
            status, reason = CAUTION, ("間隔が中央値の 5 倍を超える抜けがあります", "a gap more than five times the median spacing")
        else:
            status, reason = PASS, (("等間隔", "even") if uniform else ("不等間隔（平滑化しない限り影響なし）", "uneven (no effect unless smoothed)"))
        checks.append(Check("spacing", ("サンプリング間隔", "Sampling interval"), status, value,
                            ("平滑化するときは等間隔", "even spacing when smoothing"), reason, location=meta.get("largest_gap", "") if gap else ""))
    # kind of values
    mode_ja, mode_en = MODE_TEXT.get(mode, MODE_TEXT["unknown"])
    shown = f"{'%' if percent else ''}{mode}"
    if source == "header":
        checks.append(Check("value_kind", ("値の種類", "Kind of values"), PASS, shown, ("見出し・単位から判断", "named by the header or unit"),
                            (f"見出し '{meta.get('y_unit', '')}' から {mode_ja}", f"{mode_en} from the header '{meta.get('y_unit', '')}'")))
    elif source == "manual":
        checks.append(Check("value_kind", ("値の種類", "Kind of values"), PASS, shown, ("見出し・単位から判断", "named by the header or unit"),
                            ("スペクトルごとに手動で指定", "set by hand for this spectrum")))
    elif source == "input_default":
        checks.append(Check("value_kind", ("値の種類", "Kind of values"), CAUTION, shown, ("見出し・単位から判断", "named by the header or unit"),
                            ("見出しに記載がなく、「記載がないときの読み方」の設定で読みました", "the header says nothing; read with the input setting")))
    else:
        why = (("見出しが 1 文字（'{}'）だけで、試料名の可能性があります".format(meta.get("y_unit", "")),
                "the header is a single letter ('{}') and may be a sample name".format(meta.get("y_unit", "")))
               if source == "header_letter" else ("見出しに記載がなく、値の範囲から推定しました", "no header names the values; guessed from their range"))
        checks.append(Check("value_kind", ("値の種類", "Kind of values"), WARNING, shown + (" ?" if mode != "unknown" else ""),
                            ("見出し・単位から判断", "named by the header or unit"),
                            (why[0] + "。スペクトルの設定かサイドバーで確認・指定してください", why[1] + ". Confirm it in the spectrum settings or the sidebar")))
    if meta.get("y_percent_from_values") and source in ("header", "header_letter"):
        checks.append(Check("percent", ("% かどうか", "Percent or fraction"), CAUTION, "%", ("見出しに % がある", "a % sign in the header"),
                            ("見出しに % がなく、値が 1.5 を超えるので % と判断しました", "no % in the header; values above 1.5 read as percent")))
    # physical range of the stored values
    finite = np.isfinite(y)
    if mode in ("T", "R"):
        top = 100.0 if percent else 1.0
        bad = finite & ((y < 0) | (y > top))
        criterion = (f"0〜{top:g}{' %' if percent else ''}", f"0–{top:g}{' %' if percent else ''}")
        reason = (("範囲外の値があります（ノイズ・ベースライン補正・参照試料による）。そのまま描いています",
                   "values outside the physical range (noise, baseline or reference); drawn as they are") if bad.any() else ("", ""))
    elif mode in ("A", "KM", "LR"):
        bad = finite & (y < 0)
        criterion = ("0 以上", "0 or more") if mode != "LR" else ("0 以上（R ≤ 100 %）", "0 or more (R ≤ 100 %)")
        reason = (("負の値があります（ベースラインより下）。そのまま描いています", "negative values (below the baseline); drawn as they are")
                  if bad.any() else ("", ""))
    else:
        bad = np.zeros_like(finite)
        criterion = ("", "")
        reason = ("値の種類が不明なので評価できません", "the kind of values is unknown")
    if mode in ("T", "R", "A", "KM", "LR"):
        checks.append(Check("physical_range", ("値の物理的な範囲", "Physical range of values"), CAUTION if bad.any() else PASS,
                            f"{int(bad.sum())}", criterion, reason, location=ranges_text(x_nm, bad)))
    else:
        checks.append(Check("physical_range", ("値の物理的な範囲", "Physical range of values"), NOT_EVALUATED, "", criterion, reason))
    checks.append(Check("snr", ("信号対雑音比", "Signal-to-noise ratio"), NOT_EVALUATED, "", ("", ""),
                        ("スペクトルの構造と雑音を分ける確立した基準がないため評価していません",
                         "no established way to separate spectral structure from noise; not evaluated"), required=False))
    return checks


# ------------------------------------------------------------------------------------------ processing
def conversion_check(x_nm, invalid: np.ndarray, conversion: tuple[str, str]) -> Check:
    """Points whose converted value does not exist (drawn as gaps)."""
    invalid = np.asarray(invalid, dtype=bool)
    count = int(invalid.sum())
    return Check("conversion", ("換算できない点", "Points without a converted value"), CAUTION if count else PASS, f"{count}",
                 ("0 点", "0 points"),
                 ((f"{conversion[0]}。線の切れ目として描き、値は作っていません", f"{conversion[1]}; drawn as gaps, no values made up")
                  if count else ("", "")), location=ranges_text(x_nm, invalid))


def normalization_check(affine: dict) -> Check | None:
    if affine["requested"] == "none":
        return None
    if affine["note"]:
        return Check("normalization", ("正規化", "Normalisation"), WARNING, affine["applied"],
                     (f"指定どおり（{affine['requested']}）", f"as chosen ({affine['requested']})"),
                     (f"指定どおりにできませんでした: {affine['note']}", f"could not normalise as chosen: {affine['note']}"))
    return Check("normalization", ("正規化", "Normalisation"), PASS, affine["applied"],
                 (f"指定どおり（{affine['requested']}）", f"as chosen ({affine['requested']})"),
                 (f"×{affine['scale']:.4g}" + (f" + {affine['shift']:.4g}" if affine["shift"] else ""),
                  f"×{affine['scale']:.4g}" + (f" + {affine['shift']:.4g}" if affine["shift"] else "")))


# ------------------------------------------------------------------------------------------ Tauc
TRANSITION_N = {"direct": "n = 1/2", "indirect": "n = 2", "direct_forbidden": "n = 3/2", "indirect_forbidden": "n = 3"}
TRANSITION_TEXT = {"direct": ("直接許容", "direct allowed"), "indirect": ("間接許容", "indirect allowed"),
                   "direct_forbidden": ("直接禁制", "direct forbidden"), "indirect_forbidden": ("間接禁制", "indirect forbidden")}


def tauc_checks(fit: dict, dependence: dict | None, thresholds: dict, *, range_chosen: bool, mode: str,
                max_absorbance: float | None, clipped_in_range: int, missing_in_range: int, transition: str,
                baseline: dict | None = None, baseline_chosen: bool = True) -> list[Check]:
    """Checks of a Tauc fit. R² is shown but never decides; the range dependence, the extrapolation and the
    position of E_g relative to the fit range test what R² cannot."""
    checks: list[Check] = []
    if not fit.get("ok"):
        reason = {"points": ("範囲内の点が 3 点未満です", "fewer than three points in the range"),
                  "slope": ("範囲内の直線の傾きが正でありません（吸収端ではありません）", "the line in the range does not rise (no absorption edge there)")
                  }.get(fit.get("reason"), ("当てはめできませんでした", "the fit did not work"))
        checks.append(Check("fit", ("直線の当てはめ", "Line fit"), FAIL, f"n = {fit.get('n', 0)}", ("3 点以上・傾きが正", "≥ 3 points, rising"),
                            (reason[0] + "。E_g は出力しません", reason[1] + "; no E_g is given")))
        return checks
    n = fit["n"]
    checks.append(Check("fit_points", ("当てはめた点数", "Points in the fit"), CAUTION if n < thresholds["fit_min_points"] else PASS, f"{n}",
                        (f"{thresholds['fit_min_points']} 点以上", f"at least {thresholds['fit_min_points']}"),
                        ("点数が少なく、E_g が点の選び方に左右されます", "few points; E_g depends on which points are taken") if n < thresholds["fit_min_points"] else ("", ""),
                        provisional=True))
    checks.append(Check("range_chosen", ("当てはめ範囲の指定", "Fit range chosen"), PASS if range_chosen else NOT_EVALUATED,
                        f"{fit['e_low']:.2f}–{fit['e_high']:.2f} eV", ("吸収端の直線部を利用者が選ぶ", "the linear part of the edge, chosen by the person"),
                        ("", "") if range_chosen else ("範囲が初期値のままで、吸収端に合わせて選ばれていません", "the range is still the initial one, not chosen for this edge")))
    eg = fit["eg"]
    width = fit["e_high"] - fit["e_low"]
    if eg >= fit["e_low"]:
        checks.append(Check("eg_position", ("E_g と当てはめ範囲", "E_g and the fit range"), WARNING, f"{eg:.3f} eV",
                            ("E_g < 範囲の下端", "E_g below the range"),
                            ("直線が範囲の中で 0 を切っています。範囲が吸収端の裾を含んでいます", "the line crosses zero inside the range, which includes the foot of the edge")))
    else:
        distance = (fit["e_low"] - eg) / width
        checks.append(Check("extrapolation", ("外挿の距離", "Extrapolated distance"), CAUTION if distance > thresholds["extrapolation"] else PASS,
                            f"{distance:.2f}",
                            (f"（下端 − E_g）÷ 範囲幅 ≤ {thresholds['extrapolation']:g}", f"(lower end − E_g) ÷ range width ≤ {thresholds['extrapolation']:g}"),
                            ("範囲から E_g まで遠く外挿しています", "E_g lies far below the fitted points") if distance > thresholds["extrapolation"] else ("", ""),
                            provisional=True))
    if dependence is None or not math.isfinite(dependence.get("delta", math.nan)):
        checks.append(Check("range_dependence", ("範囲依存性 ΔE_g", "Range dependence ΔE_g"), NOT_EVALUATED, "",
                            ("範囲の両端を幅の ±10 % 動かしたときの E_g の変化", "change of E_g when each end moves by ±10 % of the width"),
                            ("範囲を動かすと当てはめができません", "no fit when the range ends are moved")))
    else:
        delta = dependence["delta"]
        status = WARNING if delta > thresholds["eg_shift_warning"] else CAUTION if delta > thresholds["eg_shift_caution"] else PASS
        checks.append(Check("range_dependence", ("範囲依存性 ΔE_g", "Range dependence ΔE_g"), status, f"{delta:.3f} eV",
                            (f"{thresholds['eg_shift_caution']:g} eV 以下（{thresholds['eg_shift_warning']:g} eV 超で WARNING）",
                             f"≤ {thresholds['eg_shift_caution']:g} eV (WARNING above {thresholds['eg_shift_warning']:g} eV)"),
                            ("範囲の両端を幅の ±10 % 動かすと E_g がこれだけ変わります。直線部が短いか、曲がっています",
                             "moving the ends by ±10 % of the width changes E_g this much: the linear part is short or curved") if status != PASS else ("", ""),
                            provisional=True))
    curvature = fit.get("curvature_pct", math.nan)
    if math.isfinite(curvature):
        checks.append(Check("curvature", ("残差の系統的な曲がり", "Systematic curvature of residuals"),
                            CAUTION if curvature > thresholds["curvature_pct"] else PASS, f"{curvature:.2f} %",
                            (f"直線の上昇幅の {thresholds['curvature_pct']:g} % 以下", f"≤ {thresholds['curvature_pct']:g} % of the line's rise"),
                            ("範囲内のデータが直線から系統的に曲がっています（R² では分かりません）", "the data bend away from the line (R² does not show this)")
                            if curvature > thresholds["curvature_pct"] else ("", ""), provisional=True))
    else:
        checks.append(Check("curvature", ("残差の系統的な曲がり", "Systematic curvature of residuals"), NOT_EVALUATED, "", ("4 点以上で評価", "needs 4 points"),
                            ("点数が足りません", "too few points"), required=False))
    if mode in ("T", "A"):
        if max_absorbance is None or not math.isfinite(max_absorbance):
            checks.append(Check("absorbance", ("範囲内の吸光度", "Absorbance in the range"), NOT_EVALUATED, "", (f"A ≤ {thresholds['abs_max']:g}", f"A ≤ {thresholds['abs_max']:g}"),
                                ("吸光度を計算できる点がありません", "no point with a computable absorbance")))
        else:
            high = max_absorbance > thresholds["abs_max"]
            checks.append(Check("absorbance", ("範囲内の吸光度", "Absorbance in the range"), WARNING if high else PASS, f"A max {max_absorbance:.2f}",
                                (f"A ≤ {thresholds['abs_max']:g}", f"A ≤ {thresholds['abs_max']:g}"),
                                ("迷光で直線性が崩れる領域を含みます。装置の測光範囲を確認してください", "includes absorbances where stray light bends the edge; check the instrument's range")
                                if high else ("", ""), provisional=True))
    else:
        checks.append(Check("absorbance", ("範囲内の反射率の下限", "Lowest reflectance in the range"), NOT_EVALUATED, "", ("", ""),
                            ("拡散反射の F(R) には確立した上限の基準がないため評価していません", "no established limit for diffuse-reflectance F(R); not evaluated"),
                            required=False))
    if clipped_in_range:
        checks.append(Check("clipped", ("負の吸収を 0 とした点", "Negative absorption set to 0"), WARNING, f"{clipped_in_range}", ("0 点", "0 points"),
                            ("範囲内に吸光度（F(R)）が負の点があり、(αhν)^{1/n} を 0 にしています。範囲を見直してください",
                             "points in the range have negative absorbance (F(R)); (αhν)^{1/n} is 0 there. Revise the range")))
    if missing_in_range:
        checks.append(Check("missing_in_range", ("範囲内の欠損点", "Missing points in the range"), CAUTION, f"{missing_in_range}", ("0 点", "0 points"),
                            ("換算できない点を除いて当てはめています", "points without a converted value are left out of the fit")))
    checks.append(Check("r2", ("決定係数 R²", "R²"), NOT_EVALUATED, f"{fit['r2']:.5f}", ("判定に使いません", "not used for the verdict"),
                        ("R² が高くても E_g が正しいとは限りません（バックグラウンドや範囲の選び方は R² に現れません）",
                         "a high R² does not make E_g right (background and range choice do not show in R²)"), required=False))
    checks.append(Check("se_eg", ("E_g の標準誤差", "Standard error of E_g"), NOT_EVALUATED, f"±{fit['se_eg']:.3f} eV", ("参考値", "reference only"),
                        ("傾きと切片の共分散から伝播。残差を独立とみなすので下限の目安です（平滑化後は特に小さく出ます）",
                         "from the slope/intercept covariance, residuals taken as independent: a lower bound (especially after smoothing)"), required=False))
    t_ja, t_en = TRANSITION_TEXT.get(transition, (transition, transition))
    checks.append(Check("assume_transition", ("前提：遷移の種類", "Assumption: kind of transition"), NOT_EVALUATED, TRANSITION_N.get(transition, ""),
                        ("", ""), (f"{t_ja}遷移と仮定しています。データからは判定できません", f"{t_en} transition assumed; not testable from the data"), required=False))
    if mode in ("T", "A"):
        checks.append(Check("assume_alpha", ("前提：α ∝ 吸光度", "Assumption: α ∝ absorbance"), NOT_EVALUATED, "", ("", ""),
                            ("反射・散乱による損失がなく膜厚が一定と仮定しています", "assumes no reflection or scattering losses and a uniform thickness"), required=False))
    else:
        checks.append(Check("assume_alpha", ("前提：α ∝ F(R)", "Assumption: α ∝ F(R)"), NOT_EVALUATED, "", ("", ""),
                            ("散乱係数が波長によらず一定（Kubelka–Munk）と仮定しています", "assumes a wavelength-independent scattering coefficient (Kubelka–Munk)"), required=False))
    if baseline is not None:
        if not baseline.get("ok"):
            reason = {"overlap": ("ベースラインの範囲が当てはめ範囲と重なっています", "the baseline range overlaps the fit range"),
                      "points": ("ベースラインの範囲の点が 3 点未満です", "fewer than three points in the baseline range"),
                      "parallel": ("ベースラインが吸収端の直線より急で、交点がありません", "the baseline is not flatter than the edge line; no crossing"),
                      "edge": ("吸収端の当てはめがありません", "no edge fit")}.get(baseline.get("reason"), ("", ""))
            checks.append(Check("baseline", ("ベースライン交点法", "Baseline intersection"), FAIL, "", ("交点が求まる", "a crossing exists"), reason))
        else:
            difference = abs(baseline["eg"] - eg)
            status = CAUTION if difference > thresholds["eg_shift_caution"] else PASS
            checks.append(Check("baseline", ("ベースライン交点法", "Baseline intersection"), status, f"{baseline['eg']:.3f} eV (Δ {difference:.3f})",
                                (f"横軸切片との差 {thresholds['eg_shift_caution']:g} eV 以下", f"within {thresholds['eg_shift_caution']:g} eV of the axis intercept"),
                                ("横軸切片との差が大きく、ギャップ以下の吸収で横軸切片が下がっている可能性があります",
                                 "far from the axis intercept: sub-gap absorption probably lowers the axis intercept") if status != PASS else ("", ""),
                                provisional=True))
            checks.append(Check("baseline_range", ("ベースライン範囲の指定", "Baseline range chosen"), PASS if baseline_chosen else NOT_EVALUATED,
                                f"{baseline['baseline']['e_low']:.2f}–{baseline['baseline']['e_high']:.2f} eV",
                                ("吸収端より下の平坦部を利用者が選ぶ", "the flat part below the edge, chosen by the person"),
                                ("", "") if baseline_chosen else ("範囲が初期値のままです", "the range is still the initial one")))
    return checks


# ------------------------------------------------------------------------------------------ indices
BAND_TEXT = {"lum": "lum", "sol": "sol", "vis": "vis", "nir": "nir", "uv": "uv"}


def index_checks(result: dict) -> list[Check]:
    checks: list[Check] = []
    q = result["quantity"]
    for name in result["values"]:
        value, coverage, covered = result["values"][name], result["coverage"][name], result["covered"][name]
        label = f"{q}_{result.get('labels', {}).get(name, name)}"
        if not math.isfinite(value):
            checks.append(Check(f"index_{name}", (f"{label} の帯域", f"{label} band"), NOT_EVALUATED, "—", ("帯域をデータが覆う", "the data cover the band"),
                                ("データがこの帯域にありません", "no data in this band"), required=False))
            continue
        out = result["out_of_range"][name]
        status = CAUTION if coverage < 0.98 or out else PASS
        reason = []
        if coverage < 0.98:
            reason.append((f"帯域の一部（{covered[0]:g}–{covered[1]:g} nm）だけの平均です", f"average over part of the band only ({covered[0]:g}–{covered[1]:g} nm)"))
        if out:
            reason.append((f"0〜100 % を外れる点 {out} 点を含めて積分しています", f"{out} points outside 0–100 % are included in the integral"))
        checks.append(Check(f"index_{name}", (f"{label} の帯域", f"{label} band"), status, f"{100 * coverage:.0f} %",
                            ("帯域を 98 % 以上覆い、値が 0〜100 %", "≥ 98 % of the band covered, values within 0–100 %"),
                            ("。".join(r[0] for r in reason), "; ".join(r[1] for r in reason)), required=False))
    checks.append(Check("index_standard", ("規格との関係", "Relation to standards"), NOT_EVALUATED, "", ("", ""),
                        ("ISO 9050 / JIS R 3106 の値ではありません（T_lum は ȳ(λ) のみで光源の重みなし、日射は AM1.5G）",
                         "not ISO 9050 / JIS R 3106 values (T_lum weights ȳ(λ) only, no illuminant; solar uses AM1.5G)"), required=False))
    return checks


def as_records(groups: Sequence[Group], lang: str) -> list[dict]:
    rows = []
    for group in groups:
        for check in group.checks:
            rows.append({"spectrum": group.name, **check.text(lang)})
    return rows


def as_document(groups: Sequence[Group]) -> list[dict]:
    """The checks in both languages, for the JSON report."""
    out = []
    for group in groups:
        out.append({"spectrum": group.name, "overall": group.overall,
                    "checks": [{**asdict(c), "item": {"ja": c.item[0], "en": c.item[1]},
                                "criterion": {"ja": c.criterion[0], "en": c.criterion[1]},
                                "reason": {"ja": c.reason[0], "en": c.reason[1]}} for c in group.checks],
                    "processing": [{"ja": a, "en": b} for a, b in group.log]})
    return out
