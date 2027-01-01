Related transforms: ["rolling_var"]
Tags: ["vector autoregression","VAR model","lead-lag","multivariate forecast"]

<text>
Forecast several related series together

Use `rolling_var` when one series may help to predict another. For a single series, use `rolling_arima`.

- Each equation has `1 + num_vars * lags` coefficients. A `window_size` that is too small for them is refused
  when the script compiles.
- When one series follows exactly from the others, there is no model, and the rows of that fit are missing.

This is not value at risk. The `var_95` and `var_99` outputs of the GARCH transforms are.
</text>

```epochscript
src = study_assets(target_timeframe=1D)
price_change = returns(src.c)
volume_change = returns(src.v)

model = rolling_var(num_vars=2, lags=1, window_size=500, step_size=21)((price_change, volume_change))
next_price_change, next_volume_change = model.forecast
price_error, volume_error = model.forecast_error
is_stable = model.is_stable
```
