Related transforms: ["rolling_egarch","rolling_gjr_garch"]
Tags: ["asymmetric volatility","leverage effect","GJR-GARCH","EGARCH"]

<text>
Forecast volatility that reacts more to falls than to rises

`rolling_gjr_garch` and `rolling_egarch` forecast volatility and let a fall count differently from a rise of
the same size. For equity returns, falls usually raise volatility more. `rolling_garch` treats both alike.

- Give both of them returns, not prices.
- Their forecasts move with every new return. The outputs of `rolling_garch` stay the same for a whole step.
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
