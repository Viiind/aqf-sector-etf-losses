"""Reproduce the sector ETF loss decomposition from local price files."""

import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


ROOT = Path(__file__).resolve().parent
SECTORS = {
    "XLB": "Materiály", "XLE": "Energetika", "XLF": "Finance",
    "XLI": "Průmysl", "XLK": "Technologie", "XLP": "Základní spotřeba",
    "XLU": "Veřejné služby", "XLV": "Zdravotnictví", "XLY": "Zbytná spotřeba",
}
BOOTSTRAP_REPS = 5000
BLOCK_LENGTH = 10
BLOCK_LENGTHS = (5, 10, 20)
SEED = 20261203
START = "2010-01-04"
END = "2026-12-02"
SPLIT = "2020-01-01"


def adjusted_prices(opening, closing, adjusted_close):
    if not all(value is not None and math.isfinite(value) and value > 0
               for value in (opening, closing, adjusted_close)):
        raise ValueError("Invalid price")
    return opening * adjusted_close / closing, adjusted_close


def decode_prices(result):
    timezone = ZoneInfo(result["meta"]["exchangeTimezoneName"])
    quote, = result["indicators"]["quote"]
    adjusted, = result["indicators"]["adjclose"]
    prices = {}
    rows = zip(result["timestamp"], quote["open"], quote["close"],
               adjusted["adjclose"], strict=True)
    for timestamp, opening, closing, adjusted_close in rows:
        day = datetime.fromtimestamp(timestamp, timezone).date().isoformat()
        if day in prices:
            raise ValueError(f"Duplicate observation: {day}")
        prices[day] = adjusted_prices(opening, closing, adjusted_close)
    return prices


def price_path(ticker):
    chart = ROOT / "data" / f"{ticker}.json"
    if chart.is_file():
        return chart
    return chart.with_suffix(".csv")


def load_csv_prices(path):
    columns = ("Open", "Close", "Adj Close")
    prices = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"Date", *columns}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path.name}: expected Date, Open, Close, and Adj Close columns")
        for row in rows:
            day = row["Date"]
            if day in prices:
                raise ValueError(f"Duplicate observation: {day}")
            try:
                prices[day] = adjusted_prices(*(float(row[column]) for column in columns))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}: invalid price on row {rows.line_num}") from error
    return prices


def load_chart(path):
    result, = json.loads(path.read_bytes())["chart"]["result"]
    return result


def load_prices(ticker):
    path = price_path(ticker)
    if not path.is_file():
        raise FileNotFoundError(f"Place {ticker}.csv or {ticker}.json in data/. See README.md.")
    if path.suffix == ".csv":
        return load_csv_prices(path)
    result = load_chart(path)
    if result["meta"]["symbol"] != ticker or result["meta"]["currency"] != "USD":
        raise ValueError(f"Unexpected symbol or currency: {ticker}")
    return decode_prices(result)


def validate_calendar(prices):
    import exchange_calendars as xcals

    calendar = xcals.get_calendar("XNYS", start=START, end=END)
    expected = calendar.sessions.strftime("%Y-%m-%d").tolist()
    if len(expected) != 4255 or (expected[0], expected[-1]) != (START, END):
        raise ValueError("Unexpected XNYS calendar boundaries or count")
    for ticker, series in prices.items():
        missing = sorted(set(expected) - series.keys())
        extra = sorted(series.keys() - set(expected))
        if missing or extra:
            raise ValueError(f"{ticker}: missing={missing}, extra={extra}")
    return expected


def decompose(opening, closing):
    overnight = np.log(opening[1:] / closing[:-1])
    intraday = np.log(closing[1:] / opening[1:])
    daily = np.log(closing[1:] / closing[:-1])
    np.testing.assert_allclose(overnight + intraday, daily, rtol=0, atol=1e-14)
    return np.column_stack((overnight, intraday)), daily


def split_periods(return_dates):
    return return_dates < SPLIT, return_dates >= SPLIT


def worst_days(daily, fraction):
    count = math.ceil(fraction * len(daily))
    return np.argsort(daily, kind="stable")[:count]


def summarize(parts, fraction):
    daily = parts.sum(axis=1)
    selected = worst_days(daily, fraction)
    overnight, intraday = parts[selected].mean(axis=0)
    return {
        "n": len(parts), "tail_n": len(selected),
        "threshold": float(daily[selected[-1]]),
        "overnight": float(overnight), "intraday": float(intraday),
        "daily": float(overnight + intraday),
        "difference": float(overnight - intraday),
        "overnight_more_negative": float(
            np.mean(parts[selected, 0] < parts[selected, 1])
        ),
    }


def draw_blocks(n, length, replicates=BOOTSTRAP_REPS, seed=SEED):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - length + 1,
                          size=(replicates, math.ceil(n / length)))
    return (starts[:, :, None] + np.arange(length)).reshape(replicates, -1)[:, :n]


def bootstrap(parts, blocks):
    daily = parts.sum(axis=1)
    difference = parts[:, 0] - parts[:, 1]
    counts = [math.ceil(fraction * len(parts)) for fraction in (0.05, 0.01)]
    draws = np.empty((len(blocks), 2))
    for i, sample in enumerate(blocks):
        ranked = np.argsort(daily[sample], kind="stable")[:counts[0]]
        selected = difference[sample[ranked]]
        draws[i] = selected.mean(), selected[:counts[1]].mean()
    return draws


def intervals(draws, point):
    point = np.asarray(point)
    scale = draws.std(axis=0, ddof=1)
    standardized = np.divide(draws - point, scale, out=np.zeros_like(draws), where=scale > 0)
    critical = np.quantile(np.max(np.abs(standardized), axis=1), 0.95)
    return {
        "pointwise": np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
        "simultaneous": np.column_stack((point - critical * scale,
                                         point + critical * scale)).tolist(),
    }


def full_statistics(parts):
    mean = parts.mean(axis=0)
    std = parts.std(axis=0, ddof=1)
    return dict(mean=mean.tolist(), std=std.tolist(), ratio=float(std[1] / std[0]),
                correlation=float(np.corrcoef(parts.T)[0, 1]))


def audit_actions(ticker, prices, dates):
    path = price_path(ticker)
    if path.suffix == ".csv":
        return []
    result = load_chart(path)
    q, = result["indicators"]["quote"]
    tz = ZoneInfo(result["meta"]["exchangeTimezoneName"])
    changes = []
    positions = {day: i for i, day in enumerate(dates)}
    for kind in ("dividends", "splits"):
        for event in result.get("events", {}).get(kind, {}).values():
            day = datetime.fromtimestamp(event["date"], tz).date().isoformat()
            i = positions[day]
            if not i:
                continue
            previous = dates[i - 1]
            factor_change = (prices[day][1] / q["close"][i]) / (
                prices[previous][1] / q["close"][i - 1])
            expected = (q["close"][i - 1] / (q["close"][i - 1] - event["amount"])
                        if kind == "dividends" else 1.0)
            if not math.isclose(factor_change, expected, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"{ticker} {day}: unexpected {kind} adjustment")
            changes.append(dict(ticker=ticker, date=day, kind=kind, source=event,
                                factor_change=factor_change, expected=expected,
                                residual=factor_change - expected,
                                raw_close_ratio=q["close"][i] / q["close"][i - 1],
                                raw_previous_close=q["close"][i - 1],
                                raw_open=q["open"][i], raw_close=q["close"][i]))
    return changes


def infer(parts, early, late, length):
    blocks = draw_blocks(len(parts[0]), length)
    draws = np.stack([bootstrap(p, blocks) for p in parts], axis=1)
    point = np.array([[summarize(p, f)["difference"] for f in (0.05, 0.01)] for p in parts])
    full_draws = np.concatenate((draws, (draws[:, :, 1] - draws[:, :, 0])[:, :, None]), axis=2)
    full_point = np.column_stack((point, point[:, 1] - point[:, 0]))
    full_intervals = intervals(full_draws.reshape(len(blocks), -1), full_point.ravel())
    values = {}
    for i, ticker in enumerate(SECTORS):
        values[ticker] = {
            key: {method: rows[i * 3 + j] for method, rows in full_intervals.items()}
            for j, key in enumerate(("five", "one", "one_minus_five"))
        }
    if length == BLOCK_LENGTH:
        period_draws = []
        period_points = []
        for mask, salt in ((early, 1), (late, 2)):
            blocks = draw_blocks(int(mask.sum()), length, seed=SEED + salt)
            period_draws.append(np.column_stack([bootstrap(p[mask], blocks)[:, 0] for p in parts]))
            period_points.append(np.array([summarize(p[mask], 0.05)["difference"] for p in parts]))
        for key, draw, point in zip(("early", "late", "late_minus_early"),
                                    [*period_draws, period_draws[1] - period_draws[0]],
                                    [*period_points, period_points[1] - period_points[0]], strict=True):
            estimates = intervals(draw, point)
            for i, ticker in enumerate(SECTORS):
                values[ticker][key] = {method: rows[i] for method, rows in estimates.items()}
    return values


def run():
    prices = {ticker: load_prices(ticker) for ticker in SECTORS}
    dates = validate_calendar(prices)
    return_dates = np.array(dates[1:])
    n = len(return_dates)
    early, late = split_periods(return_dates)
    all_parts = []
    all_actions = []
    summary = {"first_price": dates[0], "first_return": dates[1],
               "last_return": dates[-1], "funds": {}}
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with (output / "daily_returns.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "ticker", "adjusted_open", "adjusted_close",
                         "overnight_log_return", "intraday_log_return", "daily_log_return"])
        for ticker, sector in SECTORS.items():
            opening, closing = np.array([prices[ticker][day] for day in dates]).T
            parts, daily = decompose(opening, closing)
            overnight, intraday = parts.T
            all_parts.append(parts)
            all_actions.extend(audit_actions(ticker, prices[ticker], dates))
            worst = int(np.argmin(daily))
            summary["funds"][ticker] = {
                "sector": sector,
                "baseline": summarize(parts, 0.05),
                "full": full_statistics(parts),
                "one_pct": summarize(parts, 0.01),
                "early": summarize(parts[early], 0.05),
                "late": summarize(parts[late], 0.05),
                "worst": {"date": str(return_dates[worst]),
                          "overnight": float(overnight[worst]),
                          "intraday": float(intraday[worst]), "daily": float(daily[worst]),
                          "prices": [float(closing[worst]), float(opening[worst + 1]),
                                     float(closing[worst + 1])]},
            }
            writer.writerows(zip(return_dates, [ticker] * n, opening[1:], closing[1:],
                                 overnight, intraday, daily, strict=True))
    summary["inference"] = {str(length): infer(all_parts, early, late, length)
                            for length in BLOCK_LENGTHS}
    optional = price_path("SPY")
    if optional.is_file():
        spy = load_prices("SPY")
        validate_calendar({"SPY": spy})
        _, spy_daily = decompose(*np.array([spy[day] for day in dates]).T)
        summary["spy"] = {}
        for label, fraction in (("five", 0.05), ("one", 0.01)):
            selected = worst_days(spy_daily, fraction)
            summary["spy"][label] = {
                ticker: dict(overnight=float(parts[selected, 0].mean()),
                             intraday=float(parts[selected, 1].mean()),
                             difference=float((parts[selected, 0] - parts[selected, 1]).mean()),
                             n=len(selected))
                for ticker, parts in zip(SECTORS, all_parts, strict=True)
            }
    used_prices = [price_path(ticker) for ticker in SECTORS]
    if optional.is_file():
        used_prices.append(optional)
    manifest = [
        dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(used_prices)
    ]
    for filename, payload in (("data_manifest.json", manifest), ("corporate_actions.json", all_actions)):
        (output / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    run()
