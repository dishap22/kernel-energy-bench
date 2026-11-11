# Results dashboard

An interactive page of every result in this repo: kernel ladders, SM clock sweeps, power limits,
SM count and decode.

```bash
uv run --with pandas python dashboard/build_data.py   # collect the results into dashboard/data.js
```

Then open `dashboard/index.html` in a browser (straight from disk is fine; it loads d3 and fonts from a CDN).

| File | What |
|---|---|
| `build_data.py` | Reads the result CSVs and writes `data.js` |
| `data.js` | The data, generated (`window.DATA = {...}`) |
| `index.html` | The page: styles, charts and tables in one file |

Rerun `build_data.py` after new experiments and reload the page.

How the data is reduced:
- Softmax, LayerNorm, MoE: median of the 5 repeats.
- Conv: whole convolutions only (`phase == all`), not the per-phase kernels.
- Conv and attention clock sweeps don't store the lock, so it is taken from the row order
  (2100, 1800, 1500, 1200, 900, the order of their `run_clocks.sh`), checked against the measured clock.
- Decode: where several KV-split counts were tried, each kernel's lowest-energy run.
