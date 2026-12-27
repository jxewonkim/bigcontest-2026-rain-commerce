# Rainfall and local card payments (2026 Big Contest)

This analysis estimates how much the number of card payments changed, by industry, on days with at least 10 mm of rain (rain days) in Gangnam-gu, Seoul, and Chuncheon, Gangwon.

- Status: contest entry (14th Big Contest, 2026, AI data analysis division; topic: "Impact of the climate crisis on vulnerable commercial areas")
- Team: Yeokhak Yareu (2 people), led by Jaewon Kim
- How it was made: Built with AI coding agents.

The documents under `analysis/`, the figure labels, and the region and industry names in the result tables are in Korean.

## Question

The analysis estimates which industries see fewer card payments on rain days, by how much, and whether the decline is recovered within the next 7 days. From those results it builds a reference ranking of the industries and administrative dongs (neighborhoods) to check first when rain is forecast. The effect of giving support in this order has not been tested. The analysis period is July to December 2025.

## Main results

- Of the 27 industries common to both regions, the estimated same-day percentage decline in payment count on rain days was larger in Chuncheon than in Gangnam-gu for 19 before adjustment and 24 after empirical Bayes adjustment. The adjustment pulls each industry's estimate toward its regional mean, so the count can rise after adjustment when the regional means are far apart. No statistical test of the regional difference was done.
- The regional mean decline was 10.6% in Chuncheon (29 industries) and 5.5% in Gangnam-gu (43 industries). These are averages of the unadjusted log effects, with more precise estimates weighted more heavily, over all industries analyzed in each region and not only the common ones.
- Recovery was estimated for 6 industry groups. In Chuncheon, restaurants, gas stations, coffee shops and bakeries, and convenience stores were estimated not to have fully made up the lost payments within 7 days. Results for the other 2 groups in Chuncheon and all 6 in Gangnam-gu were inconclusive.
- In cross-validation by season, the mean squared error (log scale, n = 144) was 0.0338 for separate industry estimates and 0.0153 for the empirical Bayes estimates. The latter was not better than a forecast using one common value per region (0.0150).

![Percent change in payment count on rain days, by industry (labels in Korean)](docs/rain_sensitivity_by_industry.png)

## Methods

1. Quasi-Poisson distributed lag regression: the outcome is the daily payment count for each industry, and the rain variable is whether daily rainfall was at least 10 mm (0/1). The model estimates effects on the same day, 1 to 2 days later and 3 to 7 days later, together with day of week, public holidays, Chuseok, temperature and a time trend. Standard errors are HAC, which accounts for both heteroscedasticity and autocorrelation up to 7 days.
2. Empirical Bayes adjustment: there were only 26 rain days in Chuncheon and 33 in Gangnam-gu, so industry estimates are pulled toward the regional mean. The adjustment also accounts for the correlation in estimation error between industries that share the same dates.
3. Cross-validation by season: same-day rain effects by industry, estimated from July to September data, are compared with the effects observed in October to December, and the same is done in the opposite direction. For the observed effect, the payment count is divided by the mean for the same day of the week over the previous 4 weeks. The effect is the difference in the log of this ratio between rain days and reference days with little rain.
4. Priority order: industries are graded by the posterior probability of the adjusted decline in payment count, then sorted within each grade by the decline in payment amount, largest first. The score for each administrative dong is the sum, over industries, of the number of stores (from the store registry data) multiplied by that industry's decline rate. Climate normals are used only to convert losses to annual values, heat wave days only in a supplementary analysis, and foot traffic only to describe time-of-day context. None of them enter the ranking.
5. Heavy rain alerts (advisory or warning): alert days in July to September are compared with ordinary rain days. Using data that split each day into 6-hour blocks, the blocks when an alert was in effect are also compared with other blocks on the same day. The results are in the [04 results document](analysis/04_heavy_rain/results.md) (in Korean).

The analysis rules were written in configuration files (`*_config.json`) first. The rules for industry grades and priority order are in `analysis/03_vulnerability/vuln_config.json`. Items changed after seeing the results are recorded with reasons under `amendments` in the same file.

## Folder structure

| Path | Contents |
|---|---|
| `analysis/00_input_checks` | Input data checks, collection of weather observation tables |
| `analysis/01_rain_baseline` | Rain effects and one-day-ahead forecasts for 6 industry groups |
| `analysis/02_rain_followup` | 7-day recovery ratio, sensitivity to mandatory closing days |
| `analysis/03_vulnerability` | Adjustment, grading, priority order and cross-validation for all industries |
| `analysis/04_heavy_rain` | Analysis of heavy rain alert days |
| `results/` | 7 summary result tables and the script that builds and checks them |
| `docs/` | 4 result figures |

## How to run

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/). No API keys are used. Without the raw data, you can only check the summary tables.

```sh
uv run results/public_tables.py check
```

The full analysis needs the Shinhan Card payment data and the SK Telecom foot traffic data that were provided to contest participants. This repository contains neither dataset, nor any intermediate outputs. If you have the data, put them in `data/`, prepare the public data below, and run folders `00` to `04` in order, following the README in each folder (in Korean). The figures use the NanumGothic font.

All pages and guides linked in this table are in Korean.

| Public data | Source | Where to put it |
|---|---|---|
| Daily weather observations (station 108 Seoul, station 101 Chuncheon), July to December | [KMA Weather Nuri](https://www.weather.go.kr/w/weather/land/past-obs/obs-by-day.do) | Downloaded automatically by `verify_inputs.py` |
| Same data for June (used for the preceding weather in early July) | Save the [Seoul](https://www.weather.go.kr/w/weather/land/past-obs/obs-by-day.do?stn=108&yy=2025&mm=6&obs=1) and [Chuncheon](https://www.weather.go.kr/w/weather/land/past-obs/obs-by-day.do?stn=101&yy=2025&mm=6&obs=1) pages as HTML | `analysis/01_rain_baseline/sources/kma_108_202506.html`, `kma_101_202506.html` |
| List of heat wave days in 2025 | [KMA Open Data Portal](https://data.kma.go.kr/climate/heatWave/selectHeatWaveChart.do) | `ref/폭염정의및자료_2025.xlsx` (sheets `서울_2025폭염일수` for Seoul and `춘천_2025폭염일수` for Chuncheon; the date column `날짜` is in MMDD format) |
| Store registry (commercial area) data, climate normals | [Korea Public Data Portal](https://www.data.go.kr/data/15083033/fileData.do), [KMA Open Data Portal](https://data.kma.go.kr/normals/table.do) | [03 guide](analysis/03_vulnerability/sources/README.md) |
| Heavy rain alerts | [KMA Open Data Portal](https://data.kma.go.kr/data/weatherReport/wsrList.do?pgmNo=647) | [04 guide](analysis/04_heavy_rain/README.md) |

## Limitations

- This is an analysis of associations in observational data. It cannot establish that rain caused the drop in payments.
- It covers only offline payments by individuals with one card company, Shinhan Card. Spending that moved online or to delivery is not visible.
- The data cover 6 months in two regions, and rainfall for each region comes from a single weather station. The Seoul station is not in Gangnam-gu.
- Effect sizes in July to September differed from those in October to December, so practical use would require re-estimating them for each period. The ranking of administrative dongs allocates declines by store count. Declines were not observed for each dong.
- Cells with small counts may be missing from the data provided, and missing cells were left out of the sums, not filled with zeros. Declines may be overestimated for industries where such cells could make up a large share. These are marked B in the `data_tier` column of `results/rain_effect_by_industry.csv`.
- Payment amounts and losses were also calculated, but the absolute values of counts, amounts and losses are not included here, to protect the data provided.
