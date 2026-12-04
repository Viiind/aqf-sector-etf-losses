"""Export the paper's tables and figures from the local analysis summary."""

import csv
import json
import math
from pathlib import Path

from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor


ROOT = Path(__file__).resolve().parent
BLUE = HexColor("#244969")
TEAL = HexColor("#317D78")
INK = HexColor("#242C35")
GRID = HexColor("#DFE7ED")
SECTORS = {
    "XLB": "Materials", "XLE": "Energy", "XLF": "Financials",
    "XLI": "Industrials", "XLK": "Technology", "XLP": "Consumer Staples",
    "XLU": "Utilities", "XLV": "Health Care", "XLY": "Consumer Discretionary",
}


def label(drawing, x, y, text, anchor="start", size=10):
    drawing.add(String(x, y, text, textAnchor=anchor, fontName="Helvetica",
                       fontSize=size, fillColor=INK))


def legend(drawing, x, y, color, text):
    drawing.add(Rect(x, y, 10, 7, fillColor=color, strokeColor=None))
    label(drawing, x + 15, y - 0.5, text)


def plot_grid(drawing, ticks, position):
    for tick in ticks:
        x = position(tick)
        drawing.add(Line(x, 38, x, 255, strokeColor=INK if tick == 0 else GRID))
        label(drawing, x, 23, f"{tick:g}", "middle")


def tail_components(funds):
    drawing = Drawing(500, 306)
    values = [100 * fund["baseline"][key] for fund in funds.values()
              for key in ("overnight", "intraday")]
    lower = min(-2.5, math.floor(2 * min(values)) / 2)
    upper = max(0, math.ceil(2 * max(values)) / 2)

    def position(value):
        return 62 + 418 * (value - lower) / (upper - lower)

    plot_grid(drawing, (tick / 2 for tick in range(int(2 * lower), int(2 * upper) + 1)), position)
    zero = position(0)
    for index, (ticker, fund) in enumerate(funds.items()):
        y = 242 - 23 * index
        label(drawing, 18, y, ticker)
        for key, offset, color in (("overnight", 3, TEAL), ("intraday", -6, BLUE)):
            end = position(100 * fund["baseline"][key])
            drawing.add(Rect(min(zero, end), y + offset, abs(end - zero), 7,
                             fillColor=color, strokeColor=None))
    legend(drawing, 76, 271, TEAL, "Close to open")
    legend(drawing, 224, 271, BLUE, "Open to close")
    label(drawing, 250, 6, "Mean return component (log percentage points)", "middle")
    return drawing


def tail_intervals(funds, inference):
    drawing = Drawing(500, 306)
    span = max(3, math.ceil(max(abs(100 * limit) for fund in inference.values()
                                for tail in ("five", "one") for limit in fund[tail]["pointwise"])))

    def position(value):
        return 267 + 207 * value / span

    plot_grid(drawing, range(-span, span + 1), position)
    for index, (ticker, fund) in enumerate(funds.items()):
        y = 242 - 23 * index
        label(drawing, 18, y - 2, ticker)
        for key, sample, offset, color in (("five", "baseline", 4, BLUE),
                                          ("one", "one_pct", -4, TEAL)):
            low, high = (position(100 * value) for value in inference[ticker][key]["pointwise"])
            estimate = position(100 * fund[sample]["difference"])
            row = y + offset
            drawing.add(Line(low, row, high, row, strokeColor=color, strokeWidth=1.3))
            for bound in (low, high):
                drawing.add(Line(bound, row - 2, bound, row + 2, strokeColor=color))
            drawing.add(Rect(estimate - 2, row - 2, 4, 4, fillColor=color, strokeColor=None))
    legend(drawing, 76, 271, BLUE, "Worst 5%")
    legend(drawing, 224, 271, TEAL, "Worst 1%")
    label(drawing, 250, 6, "Close to open minus open to close (log percentage points)", "middle")
    return drawing


def xlk_example(example):
    drawing = Drawing(500, 210)
    levels = (100, 100 * math.exp(example["overnight"]), 100 * math.exp(example["daily"]))
    low, high = min(levels) - 2, max(levels) + 2
    labels = ("Previous close", "Session open", "Session close")
    points = [(76 + 174 * index, 51 + 116 * (value - low) / (high - low))
              for index, value in enumerate(levels)]
    for start, end in zip(points, points[1:]):
        drawing.add(Line(*start, *end, strokeColor=BLUE, strokeWidth=2))
    for (x, y), name, value in zip(points, labels, levels, strict=True):
        drawing.add(Rect(x - 2, y - 2, 4, 4, fillColor=BLUE, strokeColor=None))
        label(drawing, x, y + 9, f"{value:.2f}", "middle")
        label(drawing, x, 27, name, "middle")
    label(drawing, 250, 194, f"XLK on {example['date']}", "middle", 12)
    label(drawing, 250, 7, "Price index (previous close = 100)", "middle")
    return drawing


def write_table(output, filename, header, rows):
    with (output / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def rounded(value, digits=2):
    return f"{value:.{digits}f}"


def log_points(values):
    return [rounded(100 * value) for value in values]


def write_tables(output, funds, inference):
    write_table(output, "table-1-sample.csv", ("ETF", "Sector", "Currency", "Daily returns"),
                ((ticker, SECTORS[ticker], "USD", fund["baseline"]["n"])
                 for ticker, fund in funds.items()))
    write_table(
        output, "table-2-paired-change.csv",
        ("ETF", "1% minus 5% (log percentage points)", "Pointwise 95% lower",
         "Pointwise 95% upper", "Simultaneous 95% lower", "Simultaneous 95% upper"),
        ((ticker, *log_points((fund["one_pct"]["difference"] - fund["baseline"]["difference"],)),
          *log_points(inference[ticker]["one_minus_five"]["pointwise"]),
          *log_points(inference[ticker]["one_minus_five"]["simultaneous"]))
         for ticker, fund in funds.items()),
    )
    write_table(
        output, "table-3-full-sample.csv",
        ("ETF", "Mean close to open (log percentage points)",
         "Mean open to close (log percentage points)", "SD close to open (log percentage points)",
         "SD open to close (log percentage points)", "SD ratio (session / overnight)",
         "Correlation"),
        ((ticker, *log_points(fund["full"]["mean"]), *log_points(fund["full"]["std"]),
          rounded(fund["full"]["ratio"]), rounded(fund["full"]["correlation"], 3))
         for ticker, fund in funds.items()),
    )


def main():
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    funds = summary["funds"]
    inference = summary["inference"]["10"]
    output = ROOT / "published"
    output.mkdir(exist_ok=True)
    write_tables(output, funds, inference)
    renderSVG.drawToFile(tail_components(funds), str(output / "figure-1-tail-components.svg"))
    renderSVG.drawToFile(tail_intervals(funds, inference), str(output / "figure-2-tail-intervals.svg"))
    renderSVG.drawToFile(xlk_example(funds["XLK"]["worst"]), str(output / "figure-3-xlk-example.svg"))


if __name__ == "__main__":
    main()
