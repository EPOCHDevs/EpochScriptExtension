Related transforms: ["max_growth"]
Tags: ["Kelly criterion","half-Kelly","growth-optimal portfolio","maximum log growth"]

<text>
Weight several assets for the fastest growth

`max_growth` gives Kelly weights for several assets: the long-only portfolio whose account would have grown
fastest over the past window.

- It is about the assets' own past returns. To size a strategy from the trades it has closed, use the
  execution policy's optimal f instead.
- The weights sum to one, also when every asset lost over the window. It never borrows and never sells short.
- For half-Kelly, hold half of each weight, `half = w * 0.5`. The other half of the account stays in cash.
- Without `max_weight`, one or two assets often get everything, because the answer follows their mean returns.
  Those are the hardest thing to estimate, so what grew fastest over the window often does not do so again.
- It ignores risk except for what losses cost in growth. Use another allocator when the aim is less risk.
- The weights are missing until there are `lookback` rows. They use only the rows before their own.
</text>

```epochscript
src = study_assets(target_timeframe=1D)
rets = returns(src.c)

w = max_growth(lookback=252, step_size=21, max_weight=0.4)(rets)
half = w * 0.5

ticker = broadcast_onto(asset_spec().ticker, onto=half)
table(category="Half-Kelly weights")(key=index_of(half), by=ticker, values=(half,))
```
