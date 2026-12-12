# EDA findings (Part A)

Computed by `python -m src.eda` on the 4,000 unique orders (80 exact duplicates removed). Missing `restaurant_rating` values (165) are excluded from (a) and (b) rather than filled.

## (a) Five-number summary

|                      |   min |    Q1 |   median |    Q3 |   max |   skewness |
|:---------------------|------:|------:|---------:|------:|------:|-----------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |      12.59 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |       1.06 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |       2.6  |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 |      -0.14 |

**Most skewed column: `order_value_inr`** (skewness 12.594). Its median is close to Q1 and Q3, but a long right tail of large values (the 8 injected orders of 4,500 to 9,000 INR plus the big orders of high-spending customers) pulls the maximum far above the rest, so the distribution is strongly right-skewed.

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.

|                      |   lower_fence |   upper_fence |   below_lower |   above_upper |   total_outliers |
|:---------------------|--------------:|--------------:|--------------:|--------------:|-----------------:|
| order_value_inr      |        -31    |        705    |             0 |           410 |              410 |
| delivery_distance_km |         -2.1  |          9.9  |             0 |           105 |              105 |
| actual_delivery_min  |          9    |         89    |             0 |           105 |              105 |
| restaurant_rating    |          2.65 |          5.45 |            12 |             0 |               12 |

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

|                      |   corr_with_refund |
|:---------------------|-------------------:|
| actual_delivery_min  |             0.3323 |
| restaurant_rating    |            -0.1226 |
| order_hour           |             0.0784 |
| items_count          |             0.0503 |
| avg_order_value_inr  |             0.0366 |
| orders_last_90d      |            -0.0364 |
| customer_tenure_days |            -0.0175 |
| delivery_distance_km |             0.0161 |
| promised_eta_min     |             0.0143 |
| customer_age         |            -0.0074 |
| order_value_inr      |             0.0032 |

The strongest relationship is with `actual_delivery_min` (0.3323): later deliveries go with more refund requests. The remaining correlations are weak, as expected for a binary target with a 10.7 percent positive rate.

## (d) Refund rate by group (percent of orders with `refund_requested = 1`)

### By `city_tier`

| city_tier   |   orders |   refunds |   refund_rate_pct |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.1  |

### By `payment_mode`

| payment_mode     |   orders |   refunds |   refund_rate_pct |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.1  |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

### By `weather`

| weather   |   orders |   refunds |   refund_rate_pct |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |

Tier-2 cities (13.1 percent) and rainy orders (14.68 percent) have higher refund rates than Metro (10.05 percent) and clear weather (9.72 percent), which matches their longer delivery delays. Among payment modes, `Cash on Delivery` has the highest rate (12.1 percent) and `UPI` the lowest (10.06 percent); the spread between payment modes is small compared with the tier and weather gaps.
