Related transforms: ["rolling_egarch","rolling_gjr_garch"]
Tags: ["asymmetric volatility","leverage effect","GJR-GARCH","EGARCH"]

<text>
Forecast volatility that reacts more to falls than to rises

`rolling_gjr_garch` and `rolling_egarch` forecast volatility and let a fall count differently from a rise of
the same size. For equity returns, falls usually raise volatility more. `rolling_garch` treats both alike.

- Give both of them returns, not prices.
- A row's forecast uses only the rows before it. Compare it with the same row's return, without a lag.
- The parameters are fitted again every `step_size` rows. Between two fits they stay fixed, but the forecast
  still moves with every new return. This differs from `rolling_garch`, whose outputs stay the same for the
  whole step.
- The first output comes after `window_size` rows.
- `asymmetry` has opposite signs in the two models. When falls raise volatility more, it is above zero in
  `rolling_gjr_garch` and below zero in `rolling_egarch`.
- `distribution=studentt` estimates its degrees of freedom in each fit and returns them. `rolling_garch` keeps
  them at 8. With `distribution=normal`, `degrees_of_freedom` is missing.
- `var_95` and `var_99` are losses, as positive numbers.
- Volatility is in the units of the returns and is not annualized.
- When a fit finds no model, its rows are missing and the run says so in a warning. Do not fill them.

Neither model is better in general. Compare forecasts on rows that neither was fitted on.
</text>

```epochscript
src = study_assets(target_timeframe=1D)
rets = returns(src.c)

gjr = rolling_gjr_garch(p=1, o=1, q=1, distribution=studentt, window_size=500, step_size=21)(rets)
forecast_vol = gjr.forecast_volatility
falls_count_more = gjr.asymmetry

log_model = rolling_egarch(p=1, o=1, q=1, window_size=500, step_size=21)(rets)
log_forecast_vol = log_model.forecast_volatility
```
