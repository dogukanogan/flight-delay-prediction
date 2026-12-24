"""Build Presentation.pptx from the committed results.

    python -m pip install python-pptx
    python reports/presentation/build_slides.py --artifacts artifacts

Metrics come from reports/holdout-2023/*.json. SHAP bars come from the final_shap
output and the learning curves from the reporting.learning output, both
under --artifacts. Counts and timings that have no result file are copied
from the report (reports/paper) and marked "report" below.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent / "holdout-2023"

NAVY, TEAL, ORANGE = RGBColor(0x13, 0x30, 0x3D), RGBColor(0x22, 0x70, 0x7F), RGBColor(0xB3, 0x54, 0x26)
GREY, PALE, WHITE = RGBColor(0x5B, 0x66, 0x6D), RGBColor(0xEE, 0xF4, 0xF5), RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1C, 0x24, 0x29)


def text(slide, x, y, w, h, content, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         font="Calibri", anchor=MSO_ANCHOR.TOP, space=6):
    """One text box. A list makes one paragraph per item."""
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap, frame.vertical_anchor = True, anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(frame, side, 0)
    for index, line in enumerate(content if isinstance(content, list) else [content]):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment, paragraph.space_after = align, Pt(space)
        run = paragraph.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, font
        run.font.color.rgb = color


def box(slide, x, y, w, h, fill=PALE, shape=MSO_SHAPE.RECTANGLE):
    item = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    item.line.fill.background()
    item.shadow.inherit = False
    return item


def card(slide, x, y, w, h, head, body, color=TEAL, size=16):
    box(slide, x, y, w, h)
    text(slide, x + 0.2, y + 0.18, w - 0.4, 0.5, head, 20, color, True)
    text(slide, x + 0.2, y + 0.75, w - 0.4, h - 0.9, body, size)


def table(slide, x, y, widths, rows, size=14, height=0.34, bold_rows=()):
    grid = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)),
                                  Inches(height * len(rows))).table
    for i, width in enumerate(widths):
        grid.columns[i].width = Inches(width)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = grid.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = TEAL if r == 0 else (PALE if r in bold_rows else WHITE)
            cell.margin_top = cell.margin_bottom = 0
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            paragraph = cell.text_frame.paragraphs[0]
            numeric = all(row_[c][:1].isdigit() for row_ in rows[1:])
            paragraph.alignment = PP_ALIGN.RIGHT if numeric else PP_ALIGN.LEFT
            run = paragraph.add_run()
            run.text = value
            run.font.size, run.font.name = Pt(size), "Calibri"
            run.font.bold = r == 0 or r in bold_rows
            run.font.color.rgb = WHITE if r == 0 else INK


def bars(slide, x, y, w, h, categories, values, title, colors=None, horizontal=False,
         number_format="0.000", size=12):
    data = CategoryChartData()
    data.categories = categories
    data.add_series(title, values)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    chart = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    run = chart.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold, run.font.color.rgb = Pt(14), True, INK
    chart.font.size, chart.font.color.rgb = Pt(size), INK
    chart.value_axis.visible = False
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.minimum_scale = 0
    plot = chart.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = True
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = number_format, False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    series = plot.series[0]
    series.invert_if_negative = False
    series.format.fill.solid()
    series.format.fill.fore_color.rgb = TEAL
    for index, color in enumerate(colors or []):
        point = series.points[index]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color


def lines(slide, x, y, w, h, series, title, number_format):
    data = CategoryChartData()
    data.categories = ["10%", "25%", "50%", "100%"]
    for name, values in series:
        data.add_series(f"Set {name}", values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    chart.has_title = True
    chart.chart_title.text_frame.text = title
    run = chart.chart_title.text_frame.paragraphs[0].runs[0]
    run.font.size, run.font.bold, run.font.color.rgb = Pt(14), True, INK
    chart.font.size, chart.font.color.rgb = Pt(12), INK
    chart.has_legend, chart.legend.include_in_layout = True, False
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = max(max(v) for _, v in series) * 1.25
    chart.value_axis.has_major_gridlines = False
    chart.value_axis.visible = False
    for index, ((name, values), item) in enumerate(zip(series, chart.plots[0].series)):
        color = {"C": TEAL, "D": ORANGE}[name]
        item.smooth = False
        item.format.line.color.rgb = color
        item.marker.format.fill.solid()
        item.marker.format.fill.fore_color.rgb = color
        item.marker.format.line.color.rgb = color
        for point in (0, 3):
            label = item.points[point].data_label
            label.has_text_frame = True
            label.text_frame.text = format(values[point], ".3f" if number_format == "0.000" else ".2f")
            label.position = XL_LABEL_POSITION.BELOW if len(series) > 1 and index == 0 else XL_LABEL_POSITION.ABOVE
            label.text_frame.paragraphs[0].runs[0].font.size = Pt(12)


def page(deck, title, note):
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    heading = slide.shapes.title
    heading.left, heading.top = Inches(0.6), Inches(0.35)
    heading.width, heading.height = Inches(12.1), Inches(0.8)
    heading.text = title
    frame = heading.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.LEFT
    paragraph.font.size, paragraph.font.bold, paragraph.font.name = Pt(32), True, "Cambria"
    paragraph.font.color.rgb = NAVY
    text(slide, 12.3, 7.05, 0.6, 0.25, str(len(deck.slides)), 12, GREY, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = note
    return slide


def dark(deck, note):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = NAVY
    slide.notes_slide.notes_text_frame.text = note
    return slide


def build(artifacts):
    results = json.loads((REPORTS / "results.json").read_text())["tasks"]
    families = json.loads((REPORTS / "families.json").read_text())["tasks"]
    cancel, late, minutes = (results[t]["methods"] for t in ("cancellation", "delay_15", "delay_minutes"))

    def at(methods, key):
        entry = methods[key]
        return entry.get("at_threshold", entry)

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)

    # 1
    s = dark(deck, "Introduce the team and the one-line question: what can be known one hour before departure?")
    text(s, 0.9, 1.6, 11.5, 2.2, "Multi-Source Flight Delay and Cancellation Prediction Using Machine Learning",
         44, WHITE, True, font="Cambria")
    text(s, 0.9, 4.4, 11.5, 0.5, "Doğukan Ogan and Oğuz Arda Orhan", 24, WHITE)
    text(s, 0.9, 5.1, 11.5, 0.9, "CENG 480 · Fall 2026/2027", 18,
         RGBColor(0xC8, 0xDD, 0xE1))

    # 2
    s = page(deck, "One hour before departure, what can we know?",
             "The cutoff is the core rule: nothing observed after T-60 may enter any input.")
    text(s, 0.6, 1.35, 12, 0.5, "Delays and cancellations disrupt airline operations and passengers. "
         "A forecast helps only if it uses what is available at decision time.", 18)
    box(s, 0.9, 2.9, 11.3, 0.06, TEAL)
    for x, head, body, color in ((0.9, "Schedule known", "carrier, route, time", TEAL),
                                 (7.3, "Cutoff: T − 60 min", "prediction is made here", ORANGE),
                                 (11.6, "T", "departure", NAVY)):
        box(s, x, 2.75, 0.36, 0.36, color, MSO_SHAPE.OVAL)
        text(s, x - 0.6 if x > 1 else x, 2.15 if x < 11 else 2.2, 2.8, 0.4, head, 16, color, True)
        text(s, x - 0.6 if x > 1 else x, 3.3, 2.8, 0.4, body, 14, GREY)
    for i, (head, body) in enumerate((("Cancellation", "Probability that the flight is canceled"),
                                      ("Delay ≥ 15 min", "Probability, if the flight operates"),
                                      ("Delay minutes", "Expected minutes, never negative, if it operates"))):
        card(s, 0.6 + i * 4.1, 4.3, 3.85, 1.9, head, body)

    # 3
    s = page(deck, "What is new, and what makes it hard",
             "We do not claim a new algorithm. The novelty is in how the experiment is controlled.")
    card(s, 0.6, 1.4, 5.3, 5.3, "New in this project", [
        "Schedule, weather, airport, calendar and operations joined at one point in time",
        "Every input observable 60 minutes before departure, including the inbound aircraft",
        "Identical flights compared across richer feature sets, so each source has a measured value",
        "Claims written and models frozen before the final year was scored"], size=18)
    for i, (head, body) in enumerate((
            ("Time and place", "Local times, daylight saving, midnight rollover: everything converted to UTC"),
            ("Scale", "29.4 million history flights processed in monthly Parquet partitions"),
            ("Leakage", "Records written after the fact can reveal the outcome"),
            ("Rare and skewed targets", "1.7–2.9% cancellations; heavy-tailed delay minutes"),
            ("Shift", "The data span the pandemic, so splits are strictly by time"))):
        box(s, 6.2, 1.4 + i * 1.09, 6.5, 1.0)
        text(s, 6.4, 1.48 + i * 1.09, 6.1, 0.3, head, 17, ORANGE, True)
        text(s, 6.4, 1.82 + i * 1.09, 6.1, 0.5, body, 14)

    # 4 (report: cohort and class balance tables)
    s = page(deck, "Data: 3 million flights, split by time",
             "Kaggle sample is about one flight in ten; the full BTS files are used only for history features.")
    table(s, 0.6, 1.5, (2.9, 1.5, 1.6, 1.8), [
        ["Split", "Flights", "Canceled", "Delayed ≥15"],
        ["Train 2019–2021", "1,848,655", "2.86%", "15.84%"],
        ["Validation 2022", "687,860", "2.68%", "21.31%"],
        ["Test Jan–Aug 2023", "463,484", "1.68%", "22.81%"]], 16, 0.55)
    text(s, 0.6, 4.1, 7.8, 2.6, [
        "Source: Kaggle “Flight Delay and Cancellation Dataset (2019–2023)”, a sample of U.S. BTS records",
        "Weather: NOAA-derived airport observations; holidays from U.S. federal rules",
        "History: all 29,380,307 usable BTS flights, Jan 2019–Aug 2023",
        "Delay targets use operated flights only"], 17, space=12)
    for i, (value, label) in enumerate((("3.0 M", "study flights"), ("29.4 M", "history flights"),
                                        ("6 → 85", "model inputs, set A to D"))):
        box(s, 9.0, 1.5 + i * 1.75, 3.7, 1.55)
        text(s, 9.0, 1.65 + i * 1.75, 3.7, 0.8, value, 40, TEAL, True, PP_ALIGN.CENTER)
        text(s, 9.0, 2.5 + i * 1.75, 3.7, 0.4, label, 15, GREY, align=PP_ALIGN.CENTER)

    # 5
    s = page(deck, "Pipeline: each step adds one information source",
             "Feature sets are nested, so the difference between two sets is the value of the added source.")
    for i, (head, body) in enumerate((("1. Ingest", "CSV to monthly Parquet; stable flight ID; duplicates audited"),
                                      ("2. Align time", "Local schedule to UTC; cutoff = departure − 60 min"),
                                      ("3. Join", "Latest weather before the cutoff; labels kept separate"),
                                      ("4. Features", "Calendar, traffic, rolling outcomes, previous leg"))):
        card(s, 0.6 + i * 3.07, 1.4, 2.87, 2.1, head, body, size=15)
    table(s, 0.6, 3.9, (1.0, 8.6, 2.5), [
        ["Set", "Adds", "Inputs"],
        ["A", "Schedule: carrier, origin, destination, time, duration, distance", "6"],
        ["B", "Airport location and weather at both ends", "58"],
        ["C", "Calendar, traffic and recent outcomes from the full history", "81"],
        ["D", "The same aircraft’s previous flight (delay tasks only)", "85"]], 16, 0.45)
    text(s, 0.6, 6.4, 12.1, 0.4, "Leakage control: every encoder, scaler, prior and model is fit on "
         "2019–2021 only; trees keep missing values, linear baselines impute and scale.", 15, GREY)

    # 6
    s = page(deck, "Methods: baselines against three boosted families",
             "All families see identical rows and features with the same tuning budget.")
    for i, (head, body) in enumerate((
            ("CatBoost", ["Ordered boosting, symmetric trees", "Native handling of categories",
                          "Tuned: depth, learning rate, rounds, L2"]),
            ("LightGBM", ["Histogram splits, leaf-wise growth", "Fast on millions of rows",
                          "Tuned: leaves, min samples, learning rate, rounds, L2"]),
            ("XGBoost", ["Regularized level-wise boosting", "Native categorical splits",
                         "Tuned: depth, min child weight, learning rate, rounds, L2"]))):
        card(s, 0.6 + i * 4.1, 1.4, 3.85, 3.2, head, body, size=16)
    table(s, 0.6, 5.0, (2.6, 4.75, 4.75), [
        ["", "Classification (log loss)", "Delay minutes (absolute error)"],
        ["Constant baseline", "Training prevalence", "Training median"],
        ["Linear baseline", "L2 logistic regression", "Linear regression"],
        ["Boosted", "CatBoost · LightGBM · XGBoost", "CatBoost · LightGBM · XGBoost"]], 15, 0.42)

    # 7
    s = page(deck, "Tuning, calibration and thresholds use 2022 only",
             "2022 is split by time so that no decision reuses the months that chose the model.")
    for i, (head, body, color) in enumerate((
            ("Train", "2019–2021\nfit all models", NAVY),
            ("Select", "Jan–Jun 2022\nOptuna TPE, 12 trials", TEAL),
            ("Calibrate", "Jul–Sep 2022\nsigmoid fit", TEAL),
            ("Threshold", "Oct–Dec 2022\nraw or calibrated; max F1", TEAL),
            ("Test", "Jan–Aug 2023\nscored once", ORANGE))):
        x = 0.6 + i * 2.45
        box(s, x, 1.6, 2.3, 1.9, color)
        text(s, x, 1.8, 2.3, 0.4, head, 22, WHITE, True, PP_ALIGN.CENTER)
        text(s, x + 0.1, 2.4, 2.1, 1.0, body.split("\n"), 14, WHITE, align=PP_ALIGN.CENTER)
    card(s, 0.6, 3.95, 5.9, 2.7, "Search", [
        "Learning rate 0.03–0.3, 100–400 rounds, L2 and tree size per family",
        "At most 300,000 training rows, seed 42",
        "Objective: average precision (classes), MAE (minutes)",
        "Best setting refit on all eligible 2019–2021 rows"])
    card(s, 6.8, 3.95, 5.9, 2.7, "Choices made", [
        "Classifiers: CatBoost. Minutes: LightGBM",
        "No class weights: probabilities stay at natural prevalence",
        "Absolute error replaced squared error, which lost to a constant median"])

    # 8
    s = page(deck, "The inbound aircraft, without leaking the future",
             "BTS names the aircraft that actually flew, so Set D is somewhat optimistic. Say this openly.")
    card(s, 0.6, 1.4, 6.0, 3.4, "Previous-flight inputs", [
        "Linked if scheduled within 24 h, due at this origin, before this departure",
        "Scheduled turnaround", "Departure delay, if it had left by the cutoff",
        "Arrival delay, if it had landed", "Minutes overdue, if it had not"])
    card(s, 6.8, 1.4, 5.9, 3.4, "Two leakage traps", [
        "Broken aircraft chains were delayed far more often: a record artifact",
        "So Set D trains and scores only linked flights; the rest keep Set C",
        "Canceled flights often lack a tail number",
        "So cancellation gets no Set D inputs"], ORANGE)
    card(s, 0.6, 5.0, 12.1, 1.75, "Freeze before the test",
         "Data hashes, features, settings, models, calibration and thresholds recorded in signed manifests; "
         "five claims written down; the scorer refuses unsigned or differently built data.")

    # 9
    s = page(deck, "All methods on the same 2023 flights",
             "† = chosen on 2022 before scoring. The other families were scored afterwards for this comparison; "
             "nothing was changed because of it.")
    names = (("prevalence", "Prevalence"), ("logistic", "Logistic (A)"))
    for x, title, task, keys in (
            (0.6, "Cancellation", "cancellation",
             names + (("C:catboost", "CatBoost C †"), ("C:lightgbm", "LightGBM C"), ("C:xgboost", "XGBoost C"))),
            (6.8, "Delay ≥ 15 min", "delay_15",
             names + (("C:catboost", "CatBoost C †"), ("C:lightgbm", "LightGBM C"), ("C:xgboost", "XGBoost C"),
                      ("D:catboost", "CatBoost D †"), ("D:lightgbm", "LightGBM D"), ("D:xgboost", "XGBoost D")))):
        rows = [["Method", "AP", "AUC", "F1"]]
        for key, label in keys:
            m = families[task]["methods"][key]
            m = m.get("at_threshold", m)
            rows.append([label, f"{m['average_precision']:.3f}", f"{m['roc_auc']:.3f}", f"{m['f1']:.3f}"])
        text(s, x, 1.35, 5.8, 0.35, title, 18, TEAL, True)
        table(s, x, 1.8, (2.8, 1.0, 1.0, 1.0), rows, 14, 0.34, [i for i, r in enumerate(rows) if "†" in r[0]])
    text(s, 0.6, 3.95, 5.8, 0.35, "Delay minutes", 18, TEAL, True)
    rows = [["Method", "MAE", "RMSE"]]
    for key, label in (("median", "Median"), ("linear", "Linear (A)"), ("C:catboost", "CatBoost C"),
                       ("C:lightgbm", "LightGBM C †"), ("C:xgboost", "XGBoost C"), ("D:catboost", "CatBoost D"),
                       ("D:lightgbm", "LightGBM D †"), ("D:xgboost", "XGBoost D")):
        m = families["delay_minutes"]["methods"][key]
        rows.append([label, f"{m['mae_minutes']:.2f}", f"{m['rmse_minutes']:.2f}"])
    table(s, 0.6, 4.4, (2.8, 1.5, 1.5), rows, 13, 0.29, [i for i, r in enumerate(rows) if "†" in r[0]])
    text(s, 6.8, 5.4, 5.8, 1.4, "The three families are close. CatBoost leads most for rare cancellations, "
         "possibly through its handling of high-cardinality categories (not tested separately).", 16)

    # 10
    s = page(deck, "Information matters more than the algorithm",
             "Each bar is the frozen model of that feature set on identical flights. All step differences have "
             "95% bootstrap intervals that exclude zero.")
    colors = [GREY, TEAL, NAVY, ORANGE]
    bars(s, 0.6, 1.3, 3.5, 4.1, ["A", "B", "C"], [at(cancel, k)["average_precision"] for k in "ABC"],
         "Cancellation AP ↑", colors[:3])
    bars(s, 4.4, 1.3, 4.1, 4.1, list("ABCD"), [at(late, k)["average_precision"] for k in "ABCD"],
         "Delay ≥15 AP ↑", colors)
    bars(s, 8.7, 1.3, 4.0, 4.1, list("ABCD"), [minutes[k]["mae_minutes"] for k in "ABCD"],
         "Delay MAE, minutes ↓", colors, number_format="0.00")
    text(s, 0.6, 5.55, 12.1, 0.35, "A schedule · B + weather · C + recent operations · D + previous flight", 15, GREY)
    text(s, 0.6, 6.05, 12.1, 0.8, "Weather helps. Recent operations triple cancellation AP over weather. The inbound "
         "aircraft adds more delay AP (+0.237) than all earlier steps together.", 18, NAVY, True)

    # 11
    curves = json.loads((artifacts / "development-17" / "learning-curves" / "learning_curves.json").read_text())
    s = page(deck, "More of the same data barely helps",
             "Learning curves on Jul–Dec 2022, raw scores. One random sample per size, so no intervals. "
             "These curves chose nothing.")
    for i, (task, title, fmt) in enumerate((("cancellation", "Cancellation AP ↑", "0.000"),
                                            ("delay_15", "Delay ≥15 AP ↑", "0.000"),
                                            ("delay_minutes", "Delay MAE, minutes ↓", "0.00"))):
        lines(s, 0.6 + i * 4.1, 1.3, 3.95, 4.1,
              [(e["feature_set"], [p["score"] for p in e["points"]]) for e in curves["series"] if e["task"] == task],
              title, fmt)
    text(s, 0.6, 5.55, 12.1, 0.35, "Share of 2019–2021 training flights: 10%, 25%, 50%, 100% · "
         "C: recent operations · D: + previous flight (linked flights only)", 15, GREY)
    text(s, 0.6, 6.05, 12.1, 0.8, "Ten times more flights changes very little. To do better, the models need new "
         "information, not more rows.", 18, NAVY, True)

    # 12 (report: inbound-state table)
    s = page(deck, "Where the models are right and wrong",
             "Cancellation: half of alarms are correct but three in four cancellations are missed.")
    for x, title, entry in ((0.6, "Cancellation, Set C", at(cancel, "C")), (6.8, "Delay ≥ 15, Set D", at(late, "D"))):
        cm = entry["confusion_matrix"]
        text(s, x, 1.35, 5.8, 0.35, title, 18, TEAL, True)
        table(s, x, 1.8, (2.3, 1.8, 1.8), [
            ["", "Predicted no", "Predicted yes"],
            ["Actual no", f"{cm['tn']:,}", f"{cm['fp']:,}"],
            ["Actual yes", f"{cm['fn']:,}", f"{cm['tp']:,}"]], 16, 0.45)
        text(s, x, 3.3, 5.8, 0.4, f"Precision {entry['precision']:.3f} · Recall {entry['recall']:.3f}", 16)
    text(s, 0.6, 4.0, 12.1, 0.35, "Delay alarms by the state of the inbound aircraft", 18, TEAL, True)
    table(s, 0.6, 4.45, (4.3, 2.6, 2.6, 2.6), [
        ["Inbound at cutoff", "Recall", "Precision", "Of all late"],
        ["≥ 15 min late", "0.862", "0.753", "43.1%"],
        ["Not late", "0.306", "0.472", "41.0%"],
        ["Not yet known", "1.000", "0.949", "5.7%"],
        ["No linked inbound", "0.609", "0.614", "10.2%"]], 15, 0.36, (2,))
    text(s, 0.6, 6.45, 12.1, 0.4, "Delays that start at the gate (crew, fault, flow control) are not in the inputs.",
         16, ORANGE, True)

    # 13 (report: dashboard timing table)
    s = page(deck, "Why it predicts what it predicts",
             "Mean absolute SHAP on 128 flights of 2023 per panel. Associations, not causes. Then run the demo.")
    shap = (("global_C_cancellation", "Cancellation (Set C)",
             {"carrier_24h_cancel_rate": "Carrier cancel rate 24 h", "route_28d_cancel_rate": "Route cancel rate 28 d",
              "origin_3h_cancel_rate": "Origin cancel rate 3 h", "origin_3h_mean_delay_minutes": "Origin mean delay 3 h",
              "destination_wx_precip_1h_mm": "Destination rain 1 h", "destination_elevation_m": "Destination elevation"}),
            ("global_D_delay_15", "Delay ≥ 15 (Set D)",
             {"prior_dep_delay": "Previous departure delay", "prior_turn_minutes": "Scheduled turnaround",
              "prior_arr_delay": "Previous arrival delay", "route_28d_delay15_rate": "Route delay rate 28 d",
              "origin_3h_delay15_rate": "Origin delay rate 3 h", "carrier_24h_delay15_rate": "Carrier delay rate 24 h"}))
    for i, (name, title, labels) in enumerate(shap):
        values = pd.read_csv(artifacts / "shap-2023" / f"{name}.csv", index_col="flight_id").abs().mean()
        top = values.nlargest(6)[::-1]
        bars(s, 0.6 + i * 4.55, 1.3, 4.35, 4.2, [labels.get(c, c) for c in top.index], list(top), title,
             horizontal=True, number_format="0.00")
    card(s, 9.75, 1.4, 2.95, 4.0, "Live demo", [
        "Streamlit replay of historical flights",
        "Frozen models, previous-leg routing, weather fallback",
        "Prediction 32 ms, explanation 35 ms"], size=15)
    text(s, 0.6, 5.9, 12.1, 0.8, "A limit: two flights with recorded delays of about 2,900 minutes were both "
         "predicted at 0 minutes.", 17, ORANGE, True)

    # 14
    s = page(deck, "Risks that happened, and limitations",
             "Each risk was named in the proposal; show the response, not just the problem.")
    table(s, 0.6, 1.4, (3.0, 9.1), [
        ["Risk", "What happened and what we did"],
        ["Sample too thin", "Rolling features and tail numbers: staged the full BTS history"],
        ["Leakage", "Two sources found in the pilot; closed by the Set D routing rule"],
        ["Class imbalance", "Cancellations stayed hard: recall 0.24"],
        ["Distribution shift", "Cancellation rate fell from 2.7% (2022) to 1.7% (2023)"],
        ["FAA / aircraft data", "No historically valid match: both left out"]], 16, 0.48)
    card(s, 0.6, 4.65, 12.1, 2.15, "Limitations", [
        "The aircraft known at the cutoff may differ from the one that flew, so Set D is somewhat optimistic",
        "Severe delays are badly underpredicted; delay estimates apply only to operated flights",
        "Release times of records are approximated; no study with human users"], ORANGE)

    # 15
    s = dark(deck, "Close with the takeaway, then invite questions.")
    text(s, 0.9, 0.7, 11.5, 0.8, "Conclusion", 36, WHITE, True, font="Cambria")
    for i, (value, label) in enumerate((
            (f"{at(cancel, 'C')['average_precision']:.3f}", f"cancellation AP (schedule only: "
             f"{at(cancel, 'A')['average_precision']:.3f})"),
            (f"{at(late, 'D')['average_precision']:.3f}", f"delay ≥15 AP (schedule only: "
             f"{at(late, 'A')['average_precision']:.3f})"),
            (f"{minutes['D']['mae_minutes']:.2f}", f"delay MAE in minutes (median: "
             f"{minutes['median']['mae_minutes']:.2f})"))):
        text(s, 0.9 + i * 3.9, 1.9, 3.6, 0.9, value, 54, RGBColor(0x7F, 0xD1, 0xDE), True)
        text(s, 0.9 + i * 3.9, 2.9, 3.4, 0.8, label, 16, WHITE)
    text(s, 0.9, 4.2, 11.5, 2.2, [
        "Better information paid off far more than a different algorithm",
        "Next: live aircraft assignments, destination conditions, the aircraft’s delay over the day, "
        "quantile models for the tail",
        "Code: github.com/dogukanogan/flight-delay-prediction"], 20, WHITE, space=16)
    text(s, 0.9, 6.5, 6, 0.5, "Questions?", 28, WHITE, True, font="Cambria")
    text(s, 12.3, 7.05, 0.6, 0.25, str(len(deck.slides)), 12, WHITE, align=PP_ALIGN.RIGHT)
    return deck


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    build(parser.parse_args().artifacts).save(HERE / "Presentation.pptx")
