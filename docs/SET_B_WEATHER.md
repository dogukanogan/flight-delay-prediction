# Set B Weather and Airport Features

Set B adds airport metadata and observed weather at both ends of every route to the [Set A](SET_A_SCHEDULE.md) schedule features. It writes one weather row per Set A feature row, so flight membership stays identical to Set A. Rows with no usable weather are kept and flagged.

## Sources

| File | Use |
| --- | --- |
| `airports_reference.parquet` | Airport coordinates, elevation, and the matched NOAA ISD station for each airport |
| `airport_hourly_weather.parquet` | Observed hourly weather per station, from the same Arimancy dataset (CC BY 4.0), pinned at revision `417479c` |

```sh
curl -fL 'https://huggingface.co/datasets/Arimancy/bts-flights-weather/resolve/417479c/airport_hourly_weather.parquet' \
  -o data/raw/arimancy/airport_hourly_weather.parquet
```

The audited SHA-256 of the weather file is `a5c1c0e6467fbb0f33045508297879a1eaa96010eb33beb819d903ba1e52ce57` (270,323,856 bytes). The weather report records the checksum of the files used.

## Why the join uses the observation time

The table has an `observation_hour_utc` bucket and, separately, the real `obs_time_utc` of the report. The report falls inside the hour and late in it: the median is minute 53, the first percentile minute 47, and the maximum minute 59. A bucket labelled 09:00 therefore holds a report made around 09:53. With the prediction cutoff 60 minutes before departure, joining on the bucket label would read reports made after the cutoff. Arimancy's own prejoined flight table has the same problem for our cutoff, because it defines its cutoff as the scheduled departure time.

The builder joins on the report time instead: it takes the latest observation for the airport's station with `obs_time_utc <= cutoff_utc - report_lag_minutes`. The source records when the weather was observed, not when it was published, so `--report-lag-minutes` lets you test a conservative delay. A row that breaks the rule stops the build and nothing is published.

## Build

Build [Set A](SET_A_SCHEDULE.md) first. Use a new output directory for each build.

```sh
python -m flight_delay_prediction build-set-b \
  --features data/processed/set-a-v1 \
  --airports data/raw/arimancy/airports_reference.parquet \
  --weather data/raw/arimancy/airport_hourly_weather.parquet \
  --output data/processed/set-b-v1-lag0 \
  --report-lag-minutes 0
```

| Option | Default | Meaning |
| --- | ---: | --- |
| `--report-lag-minutes` | 0 | Observation is usable only this long after its timestamp |
| `--max-age-minutes` | 360 | Older observations are treated as missing |
| `--stale-after-minutes` | 120 | Older observations are kept but flagged stale |

| Output | Contents |
| --- | --- |
| `split=NAME/service_month=YYYY-MM/weather.parquet` | One row per Set A flight ID with `flight_id`, airport latitude, longitude, and elevation for both ends, 20 weather variables for each end, and per end the observation age in minutes, a missing flag, a stale flag, and the observation timestamp |
| `weather_report.json` | Parameters, join rule, checksums, match and stale counts, observation age percentiles, the model input column list, and `point_in_time_violations` |
| `coverage_by_month.csv`, `coverage_by_origin.csv` | Matched rows by service month and by origin airport |

The observation timestamp is an audit column and is not a model input. Weather variables are temperature, dew point, humidity, wind speed, gust and direction, visibility, ceiling, pressure, precipitation, snow depth, sky cover, thunderstorm, snow, freezing precipitation, fog, rain, flight category, and special-report count. Join to the features on `flight_id`.

## Coverage on the Kaggle v7 sample (2,999,999 flights)

| Report lag | Both ends matched | Origin stale | Median age | 95th percentile age |
| ---: | ---: | ---: | ---: | ---: |
| 0 min | 99.97% | 0.02% | 28 min | 57 min |
| 15 min | 99.97% | 0.02% | 47 min | 72 min |
| 30 min | 99.97% | 0.03% | 62 min | 87 min |

Coverage barely depends on the lag, since the table has an observation almost every hour. Two Puerto Rico origins are the exception: BQN matches 778 of 906 flights and PSE 83 of 289. The 2022 and 2023 months are all above 99.9%.

A missing end still yields a row with null weather and `*_wx_missing = true`, so the same flights can be scored with a Set A fallback.
