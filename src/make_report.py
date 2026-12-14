"""Build report.pdf from report.md content (condensed) + December chart."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
styles = getSampleStyleSheet()
story = []


def h(text, level=1):
    story.append(Paragraph(text, styles[f"Heading{level}"]))


def p(text):
    story.append(Paragraph(text, styles["BodyText"]))
    story.append(Spacer(1, 3 * mm))


def table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9DAFB3")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)
    story.append(Spacer(1, 4 * mm))


h("Freight Rate Prediction — Assessment Report")
h("Data", 2)
p("Train: 48,000 loads, 2025-01-01 to 2025-10-31, 64 pickup / 64 delivery "
  "cities, target posted_rate (median $2,031). Scoring set: 12,000 loads, "
  "2025-11-01 to 2025-12-31, 72 cities — 8 cities never appear in train, so "
  "unseen cities must be handled gracefully. Equipment median rate-per-mile: "
  "Dry Van $2.05, Reefer $2.31, Flatbed $2.22. Distance correlates ~0.91 with "
  "rate, but rate-per-mile falls with distance ($2.75/mi under 250 mi vs "
  "$1.91/mi over 2,000 mi), motivating log-distance and a log target.")
h("EDA findings", 2)
p("Median rate-per-mile is stable month to month ($2.03–$2.25), peaking "
  "mid-year alongside market_index. Day-of-week effect is small. Weight, "
  "market_index and quote_signal correlate weakly alone (r ≈ 0.05–0.08) but "
  "rank among top model features jointly. Coordinates are reliable: one fixed "
  "lat/lon per city, road/straight-line distance ratio 1.14–1.27 (5th–95th "
  "percentile). December coordinates are filled from the train city map.")
h("Data-quality issues and handling", 2)
table([
    ["Issue", "Count", "Handling"],
    ["Missing weight", "300 train / 165 val", "NaN + flag; LightGBM handles NaN"],
    ["Non-positive weight", "292 train / 145 val", "Treated as missing + flag"],
    ["Missing market_index", "374 train / 249 val", "NaN + flag"],
    ["Rate-per-mile outliers (max $14.13)", "583 train rows", "Dropped from training only; predictions clipped $0.90–$5.00/mi"],
    ["Unseen validation cities", "8 cities", "Target encoding falls back to global mean"],
], [55 * mm, 35 * mm, 80 * mm])
h("Validation approach", 2)
p("Scoring period (Nov–Dec) is strictly after train (Jan–Oct), so validation "
  "mimics deployment: train Jan–Sep 2025 (42,634 rows after outlier removal), "
  "validate Oct 2025 (4,783 rows). Random splits would leak future market "
  "conditions. Encoders are fit on the training slice only; training rows use "
  "out-of-fold target encodings (no self-leakage).")
h("Model reasoning", 2)
p("LightGBM gradient boosting: non-linear tabular effects, native NaN "
  "handling. Features: distance/log-distance, weight, equipment, "
  "market_index, quote_signal, lat/lon + haversine, date features, smoothed "
  "city target encodings, city/lane frequencies, missingness flags. "
  "log(rate) beat log(rate-per-mile) on October and was chosen. Final model "
  "is a 5-seed ensemble retrained on all Jan–Oct data.")
h("October 2025 results", 2)
table([
    ["Model", "MAE ($)", "RMSE ($)", "MAPE"],
    ["Baseline: median rate-per-mile × distance", "197.94", "294.50", "9.28%"],
    ["Baseline: Ridge on log(rate)", "56.32", "110.47", "3.00%"],
    ["LightGBM log(rate-per-mile)", "54.37", "116.61", "2.42%"],
    ["LightGBM log(rate)", "50.05", "109.75", "2.34%"],
    ["LightGBM log(rate), 5-seed ensemble (final)", "49.99", "109.70", "2.33%"],
], [85 * mm, 28 * mm, 28 * mm, 29 * mm])
h("Predictions", 2)
p("Validation: 12,000 predictions, min $204.78, median $2,029.12, mean "
  "$2,355.16, max $6,649.47. December fixed lane (Lexington to Fort Wayne, "
  "360 mi, Dry Van, 32,000 lb): $861.04–$866.71 across the month "
  "(≈$2.40/mi, plausible for a short haul) with small day-to-day variation.")
story.append(Image(str(ROOT / "scorer_results" / "candidate_december.png"),
                   width=170 * mm, height=75 * mm))
h("Limitations", 2)
p("Trees cannot extrapolate date/market trends beyond October; Nov–Dec drift "
  "is captured only via market_index/quote_signal. Unseen-city lanes rely on "
  "coordinates and distance rather than learned city effects.")

SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4,
                  title="Freight Rate Prediction — Assessment Report").build(story)
print("wrote", ROOT / "report.pdf")
