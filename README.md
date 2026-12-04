# When Do the Largest Daily Losses of Sector ETFs Occur?

This project for **Applied Quantitative Finance in Python** asks whether the largest daily losses in U.S. sector ETFs occur between the previous close and the next open or during the main trading session.

The sample covers **XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, and XLY**. It contains 4,255 price observations from **January 4, 2010 through December 2, 2026**, yielding 4,254 daily returns per fund. SPY is used for a supplementary common-market-day comparison.

## Method and findings

Adjusted close and an opening price adjusted by the same day's close-to-adjusted-close factor produce additive close-to-open and open-to-close log returns. The lowest 213 daily returns (5%) and lowest 43 (1%) are selected separately for each ETF. Moving-block bootstrap samples use 5,000 replicates, with 10-session blocks and sensitivity checks at 5 and 20 sessions. The bootstrap ranks days again in each replicate and uses shared blocks across funds. The paired change between tail thresholds is evaluated alongside pointwise and simultaneous 95% intervals.

- At 5%, all nine point estimates show larger average losses during the session. The largest estimated difference is 1.41 log percentage points for utilities (XLU). Six funds have positive simultaneous 95% intervals across all three block lengths.
- At 1%, the point estimate reverses for six funds. Every paired 95% interval for the change includes zero at all three block lengths. XLU alone has a positive simultaneous 95% interval at 1% across all three block lengths.
- On the worst 1% of SPY days, eight sectors have larger average close-to-open losses. This comparison is descriptive.

## Files

| File or directory | Purpose |
| --- | --- |
| `analysis.py` | Validates trading dates, decomposes returns, and calculates estimates and intervals. |
| `test_analysis.py` | Automated tests for the calculations, price inputs, and calendar. |
| `build_report.py` | Exports publication tables and figures from the analysis summary. |
| `requirements.txt` | Pinned Python dependencies. |
| `published/` | Three [result tables](published/table-1-sample.csv) and three [figures](published/figure-1-tail-components.svg) from the study. |

## Reproduce the analysis

1. Use Python 3.12. Run `python -m venv .venv` and activate it with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Install dependencies with `python -m pip install -r requirements.txt`.
2. Obtain authorized daily USD historical prices. On Yahoo Finance, open **Historical Data** for each symbol, select daily historical prices over January 4, 2010 through December 2, 2026, and use **Download** if your account and the instrument allow it. Yahoo's download help lists a Gold subscription requirement. A licensed extract with equivalent fields and adjustment conventions can also be used. [Yahoo Help](https://uk.help.yahoo.com/kb/historical-prices-sln2311.html) · [Yahoo Terms](https://legal.yahoo.com/ie/en/yahoo/terms/otos/index.html)
3. Keep the inputs local in `data/`, named `XLB.csv` through the other tickers (and `SPY.csv` for the supplementary comparison). Each CSV uses `Date,Open,Close,Adj Close` with dates in `YYYY-MM-DD` format. Additional columns are ignored. Use split-adjusted Open and Close and split- and distribution-adjusted Adj Close, retaining the precision of the export. Include all 4,255 XNYS sessions and exclude any dates outside the study window. The script also accepts authorized local Yahoo chart JSON named by ticker. When both formats are present for a ticker, it uses the JSON. The corporate-action audit uses event records from chart JSON.
4. From the repository root, run:

   ```sh
   python analysis.py
   python build_report.py
   ```

   The detailed output, including input hashes and daily returns, stays in the ignored `results/` directory. The report script refreshes the aggregate tables and figures in `published/`. Figure 3 shows normalized levels from the paper's XLK example.

## Run the tests

```sh
python -m unittest -v
```

The tests use synthetic prices and the pinned calendar. They run without market-data files or network access.

## Limitations

The sample covers nine long-history U.S. sector funds. Daily prices reveal the two return components but cannot identify which news caused a move or establish executable prices and trading costs. The 1% tails contain 43 trading days per fund, so estimates at that cutoff have substantial sampling uncertainty. The published results were computed from the December 3, 2026 data snapshot. Later exports can have revised adjusted prices or different rounding, which may affect exact replication.
