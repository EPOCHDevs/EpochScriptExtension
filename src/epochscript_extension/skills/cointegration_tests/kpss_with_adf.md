Related transforms: ["adf","kpss"]
Tags: ["KPSS","trend stationarity"]

<text>
Confirm stationarity with KPSS and ADF together

`kpss` and `adf` test opposite null hypotheses, so read their `is_stationary` flags together:

| `adf` flag | `kpss` flag | Reading |
| -- | -- | -- |
| 1 | 1 | Both agree that the series is stationary |
| 0 | 0 | Both agree that it is not |
| 1 | 0 | They disagree. Look for a trend or a break |
| 0 | 1 | Neither test rejects. The sample does not settle it |
</text>

```epochscript
src = study_assets(target_timeframe=1D)
spread = src.c - sma(src.c, period=20)

unit_root = adf(window=250, deterministic=c)(spread)
stationary = kpss(window=250, deterministic=c)(spread)

one = broadcast_onto(1, onto=stationary.is_stationary)
both_agree = (unit_root.is_stationary == one) and (stationary.is_stationary == one)
```
