Related transforms: ["rolling_var"]
Tags: ["vector autoregression","VAR model","lead-lag","multivariate forecast"]

<text>
Forecast several related series together

`rolling_var` forecasts 2 to 10 series together, each from the recent past of all of them. Use it when one
series may help to predict another. For a single series, use `rolling_arima`.

- Pass the series as one tuple, `((a, b))`. `num_vars` must equal their number.
- Give it series without a trend, such as returns or changes, not prices.
- `forecast` and `forecast_error` have one value per series, in the order of the inputs.
- A row's forecast uses only the rows before it. Compare it with the same row's value, without a lag.
- A row where any of the series is missing is left out.
- Each equation has `1 + num_vars * lags` coefficients. A `window_size` that is too small for them is refused
  when the script compiles.
- `is_stable` is 0 when the fitted model does not return to its mean after a shock. Do not rely on its forecasts then.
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
