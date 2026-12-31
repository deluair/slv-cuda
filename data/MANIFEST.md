# Empirical inputs

Verified on 2026-12-30. Row counts exclude headers. SHA-256 covers file bytes.

| File | Vintage | Rows | Columns | SHA-256 |
|---|---|---:|---:|---|
| industry.csv | 2000-01-03 to 2026-10-30 | 6748 | 50 | 3f891229ebf4511f023b0f7610aa91f357a40b7650c0b67d4481cd2c3e9dd539 |
| spx_2013_06_24_chain.csv | 2013-06-24 close | 173 | 16 | d58e012a6cd782e0efab2db9b74f50f9728769afc262d38e44c915c0cafaa177 |

## Industry returns

VERIFIED against Kenneth R. French's [49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip), CRSP 202610 vintage, archive SHA-256 `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353`. All dates and 49 value-weighted columns in the first section from 2000 onward match the staged `ff49_daily_2000_2026.csv` (SHA-256 `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`) after dividing percentages by 100. No missing sentinels in this period. Removed trailing decimal zeros, retained YYYYMMDD and decimal simple returns.

## Index options

VERIFIED against [CRAN RND 1.2](https://cran.r-project.org/src/contrib/RND_1.2.tar.gz), archive SHA-256 `05b18330fbe734153a9e387402f16ee9242bc54ff12a0a7e20880dc2df5585e6`. The package's `man/sp500.2013.06.24.Rd` credits CBOE, records 53 days to expiry and a closing index level of 1573.09. The nine strike, bid, ask, volume and open interest vectors match the XDR vectors in `data/sp500.2013.06.24.rda` exactly. The staged CSV is unchanged. Its T is rounded in years. The CLI uses that input as supplied and computes midpoints in index points.

COULD NOT CONFIRM the derivation of the staged rate, implied dividend yield and IV fields. Calibration ignores these fields and estimates carry from put-call parity. The archive URLs may change with revisions. The upstream data retain their respective terms.
