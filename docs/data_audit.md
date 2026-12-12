# Data audit (Part A)

All numbers below are printed by `python -m src.data` on the committed `data/raw/orders.csv`.

## Raw file summary

- Raw shape: **4080 rows x 21 columns**
- Fully duplicated rows: **80**
- Unique orders after removing duplicates: **4000**
- Distinct customers: **1048**
- Refund rate on unique orders: **427 / 4000 = 10.675 percent**

## Data type and missing values per column

|                      | dtype   |   missing_raw |   missing_after_dedup |   missing_after_cleaning |
|:---------------------|:--------|--------------:|----------------------:|-------------------------:|
| order_id             | object  |             0 |                     0 |                        0 |
| customer_id          | object  |             0 |                     0 |                        0 |
| order_date           | object  |             0 |                     0 |                        0 |
| order_hour           | int64   |             0 |                     0 |                        0 |
| city                 | object  |             0 |                     0 |                        0 |
| city_tier            | object  |             0 |                     0 |                        0 |
| cuisine_category     | object  |             0 |                     0 |                        0 |
| membership_level     | object  |             0 |                     0 |                        0 |
| payment_mode         | object  |             0 |                     0 |                        0 |
| weather              | object  |             0 |                     0 |                        0 |
| items_count          | int64   |             0 |                     0 |                        0 |
| order_value_inr      | int64   |             0 |                     0 |                        0 |
| delivery_distance_km | float64 |             0 |                     0 |                        0 |
| promised_eta_min     | int64   |             0 |                     0 |                        0 |
| actual_delivery_min  | int64   |             0 |                     0 |                        0 |
| restaurant_rating    | float64 |           169 |                   165 |                        0 |
| customer_age         | float64 |           195 |                   189 |                        0 |
| customer_tenure_days | int64   |             0 |                     0 |                        0 |
| orders_last_90d      | int64   |             0 |                     0 |                        0 |
| avg_order_value_inr  | int64   |             0 |                     0 |                        0 |
| refund_requested     | int64   |             0 |                     0 |                        0 |

## `df.describe()` of numeric columns (raw file)

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## Cleaning choices

1. **Duplicates.** The 80 rows are exact copies of other rows (same `order_id` and every other value), so they carry no new information and would double-count those orders in every statistic and give them double weight in training. `drop_duplicates(keep="first")` removes them, leaving 4000 rows with a unique `order_id`.
2. **`order_date`.** Stored as text in `DD-MM-YYYY` form. It is parsed with the explicit format `%d-%m-%Y`; an explicit format avoids pandas guessing month-first and silently swapping day and month for dates such as 05-03-2026.
3. **`restaurant_rating` (165 missing after de-duplication).** Filled with the **median (4.1)**. Ratings are bounded (2.5 to 5.0) and slightly skewed, and the median is robust to that; it is also a real rating value on the one-decimal scale, whereas the mean would invent a value no restaurant has.
4. **`customer_age` (189 missing after de-duplication).** Filled with the **median (41.0)**. Age is roughly uniform between 18 and 65, so mean and median are close, but the median is a whole year and is not pulled by any extreme ages. The ages are missing for whole customers at random (about 5 percent), so there is no better per-customer source to fill from.
5. **Outliers in `order_value_inr`.** IQR rule on the unique orders: Q1 = 245.0, Q3 = 429.0, lower fence = -31.0, upper fence = 705.0 INR. **410 orders** fall outside the fences and are marked `is_high_value_order = True` instead of being deleted. Only 8 values (4,500 to 9,000 INR) were injected as extreme outliers; the rest are genuine big orders from the high-spending customer group, whose average order value is around 750 INR. Deleting them would be wrong here: it would throw away about 10 percent of real orders, remove almost a whole customer type from training, and the model would never learn how such orders behave. Tree models are not hurt by large values, and the flag lets later Parts treat them separately if needed.

## Feature engineering choices (`src/features.py`)

- **`distance_band` edges (km):** [0, 2, 4, 6, 9, 15] with labels ['0-2km', '2-4km', '4-6km', '6-9km', '9km+']. `delivery_distance_km` is clipped to 0.4 to 14 km by the generator, so every row lands in a band (checked in code: zero missing bands).
- **`membership_level_code`:** explicit mapping Basic = 0, Silver = 1, Gold = 2. An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which places Gold below Silver and tells a model the wrong order; the explicit map keeps the real ranking Basic < Silver < Gold.
- **No scaling in `build_features`.** Scaling statistics (mean and standard deviation) must be learned from the training rows only, so scaling is done inside the modelling pipeline in Part B after the train/test split. If we scaled here, the test rows would leak into the scaler and the test score would no longer be an honest estimate of performance on unseen orders.
- **Known simplification:** the cleaning statistics above (medians, IQR fences) and the customer segmentation in Part B are computed on all 4,000 rows by design, before the split. This lets a small amount of test-set information into the fill values and segments; with such simple statistics the effect is negligible, but it is a known simplification, not a leak-free pipeline.
