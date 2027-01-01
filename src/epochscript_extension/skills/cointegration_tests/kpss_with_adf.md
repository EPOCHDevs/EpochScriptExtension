Related transforms: ["adf","kpss"]
Tags: ["KPSS","trend stationarity"]

<text>
Confirm stationarity with KPSS and ADF together

`kpss` tests a series for stationarity, and its null hypothesis is the opposite of the one in `adf`. For
`kpss`, the series is stationary until the test rejects it. For `adf`, it has a unit root until the test
rejects that. Read the two together:

| `adf` flag | `kpss` flag | Reading |
| -- | -- | -- |
| 1 | 1 | Both agree that the series is stationary |
| 0 | 0 | Both agree that it is not |
| 1 | 0 | They disagree. Look for a trend or a break |
| 0 | 1 | Neither test rejects. The sample does not settle it |

- `is_stationary` is 1 when the test does not reject. For `kpss` that is weaker evidence than a rejection by `adf`.
- `deterministic=c` tests stationarity around a constant, `ct` around a linear trend. `nc` is refused.
- `p_value` never goes below 0.01 or above 0.10, because the published table ends there.
- `lags=0`, the default, lets the test choose its lags in each window.
- `window_type` accepts `Rolling`, `Expanding` and `Full`, as in `adf`. `Full` gives one value for each output.
- `significance` accepts 0.01, 0.05 and 0.10.
</text>

```epochscript
src = study_assets(target_timeframe=1D)
spread = src.c - sma(src.c, period=20)

unit_root = adf(window=250, deterministic=c)(spread)
stationary = kpss(window=250, deterministic=c)(spread)

one = broadcast_onto(1, onto=stationary.is_stationary)
both_agree = (unit_root.is_stationary == one) and (stationary.is_stationary == one)
```
