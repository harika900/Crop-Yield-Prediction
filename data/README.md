# G2F maize data

The [2024 Genomes to Fields competition training release](https://doi.org/10.25739/78mn-4394) supplies the observations. The research team describes the files in [Chen et al., BMC Research Notes](https://doi.org/10.1186/s13104-026-07629-5). The G2F collaborators measured the plots. NASA Langley Research Center POWER supplied weather. This project uses the historical training seasons only. It defines a different prediction task from the original hybrid competition.

## Reproduction

The three compressed CSV files contain selected columns from a [pinned mirror of the public training data](https://github.com/ldcesilva/GxE4GoodY/tree/2fa148da3038b803ef353536ca77b8ae48db42f0/Data/Challenge2024/Training_data). All source rows are retained. Only columns, text encoding, missing value formatting and compression change. No randomly generated measurements enter training. See `src/sources.py` for the column lists, upstream filenames and full source checksums. A fresh download is optional. The files under `raw/` are not modified by normal training.

| Extract | Rows | Meaning |
| --- | ---: | --- |
| trials.csv.gz | 173,960 | Plot-level planting date, harvest date and grain yield, 2014–2023 |
| soil.csv.gz | 186 | Lab report per environment, 2015–2023 |
| weather.csv.gz | 98,236 | Daily records for 269 environments |

The audit counts failures in order. A trial with no matching report is counted first and is not counted a second time if weather is also missing. In the 272 starting environments, 87 have no matching report, 60 more have reports after day 90 and one more lacks complete weather. The 124 retained environments include 16 missing nitrogen values, 2 missing pH measurements, 7 missing organic matter results and 19 missing texture classes. No complete nutrient sample is invented. Training-fold medians and a missing texture category handle these values.

One soil record for ONH1_2017 lists 2018 in the Year field. It fails the exact environment-and-year join and is among the 87 unmatched trials. Its report in January 2018 would also have missed the day-90 cutoff.

## Field definitions

| Field | Source and unit |
| --- | --- |
| Env, Year | Trial identifier and calendar year for joining and splitting only |
| yield_t_ha | Mean of available Yield_Mg_ha values for the trial, in metric tonnes per hectare |
| ph | 1:1 soil pH |
| n_ppm, p_ppm, k_ppm | Nitrate nitrogen, Mehlich III phosphorus and potassium in parts per million |
| om_pct | Organic matter by loss on ignition, percent |
| texture | Lab soil texture class |
| rain_mm | Sum of PRECTOTCORR in millimetres for days 1–90 |
| temp_c | Mean of daily T2M, °C, days 1–90 |
| humidity_pct | Mean of RH2M, percent, days 1–90 |
| late_max_c | Mean T2M_MAX, °C, days 61–90 |
| hot_days | Number of days in 1–90 with maximum temperature at least 32 °C |
| rain_temp | rain_mm multiplied by temp_c, computed automatically |

Read the soil numbers as measurements in the listed units. They are not nutrient application rates. The hot-day threshold and late window are model features chosen for the exercise. They are not universal agronomic limits.
