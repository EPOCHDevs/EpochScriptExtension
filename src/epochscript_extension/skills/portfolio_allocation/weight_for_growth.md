Related transforms: ["max_growth"]
Tags: ["Kelly criterion","half-Kelly","growth-optimal portfolio","maximum log growth"]

<text>
Weight several assets for the fastest growth

`max_growth` gives the Kelly weights. Multiply them by 0.5 for half-Kelly.

- To size a strategy from the trades it has closed, use the execution policy's optimal f instead.
- `max_growth` ignores risk except for what losses cost in growth. Use another allocator when the aim is less risk.
- The first weights come on the row after the first `lookback` rows.
</text>

```epochscript
src = study_assets(target_timeframe=1D)
rets = returns(src.c)

w = max_growth(lookback=252, step_size=21, max_weight=0.4)(rets)
half = w * 0.5

ticker = broadcast_onto(asset_spec().ticker, onto=half)
table(category="Half-Kelly weights")(key=index_of(half), by=ticker, values=(half,))
```
