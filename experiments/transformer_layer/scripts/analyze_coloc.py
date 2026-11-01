#!/usr/bin/env python3
"""Summarise run_coloc.sh output into coloc_summary.md.
   python3 scripts/analyze_coloc.py [results_coloc.csv]
Each setting ran for a fixed window and finished some prefill layers (np) and decode layers (nd).
'serial' = the same np + nd done one phase after the other on all SMs, costed from the
prefill_alone / decode_alone rows. Two baselines:
  same clock   : serial at the clock this row ran at   (is co-location better than taking turns?)
  default      : serial at the default clock            (what you save overall vs doing nothing)
"""
import sys
import pandas as pd

f = sys.argv[1] if len(sys.argv) > 1 else 'results_coloc.csv'
d = pd.read_csv(f)
out = []
P = out.append


def clk(l):
    return 'default' if l == 0 else '%d MHz' % l


def pct(x):
    return '%+.1f%%' % (100 * (x - 1))


def unit(g):
    pa = g[g.config == 'prefill_alone'].iloc[0]
    da = g[g.config == 'decode_alone'].iloc[0]
    return pa.energy_J / pa.prefill_layers, pa.time_s / pa.prefill_layers, da.energy_J / da.decode_layers, da.time_s / da.decode_layers


locks = sorted(d.lock_mhz.unique(), key=lambda c: (c != 0, -c))
if 0 not in locks:
    sys.exit('need the default-clock rows')
Ep0, tp0, Ed0, td0 = unit(d[d.lock_mhz == 0])
P('# Prefill + decode co-location\n')
P('Alone on all SMs at default clock: prefill %.1f mJ, %.2f ms per layer; decode %.2f mJ, %.3f ms per layer.\n'
  % (Ep0 * 1e3, tp0 * 1e3, Ed0 * 1e3, td0 * 1e3))
rows = []
for l in locks:
    g = d[d.lock_mhz == l]
    Ep, tp, Ed, td = unit(g)
    P('## %s\n' % clk(l))
    P('Alone on all SMs: prefill %.1f mJ / %.2f ms, decode %.2f mJ / %.3f ms per layer.\n' % (Ep * 1e3, tp * 1e3, Ed * 1e3, td * 1e3))
    P('| setting | prefill SMs | decode SMs | W | MHz | prefill layers/s | decode layers/s | E vs serial (same clock) | time vs serial | E vs serial (default clock) | time vs serial (default) |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    for _, r in g.iterrows():
        Es0 = r.prefill_layers * Ep0 + r.decode_layers * Ed0
        Ts0 = r.prefill_layers * tp0 + r.decode_layers * td0
        e0, t0 = r.energy_J / Es0, r.time_s / Ts0
        rows.append((l, r.config, r.kp, r.kd, r.energy_vs_serial, r.time_vs_serial, e0, t0, r['pass']))
        P('| %s%s | %d | %d | %.0f | %.0f | %.1f | %.1f | %s | %s | %s | %s |' % (
            r.config, '' if r['pass'] else ' ✗', r.kp, r.kd, r.power_W, r.sm_mhz, r.prefill_per_s, r.decode_per_s,
            pct(r.energy_vs_serial), pct(r.time_vs_serial), pct(e0), pct(t0)))
    P('')

R = pd.DataFrame(rows, columns=['lock', 'config', 'kp', 'kd', 'e_same', 't_same', 'e_def', 't_def', 'pass'])
both = R[(R.config.str.startswith('split') | (R.config == 'both_shared')) & (R['pass'] == 1)]
P('## Best co-located settings\n')
P('| ranking | clock | setting | E vs serial same clock | time | E vs serial default | time |\n|---|---|---|---|---|---|---|')
for lab, key in [('lowest energy vs default serial', 'e_def'), ('lowest energy vs same-clock serial', 'e_same')]:
    r = both.loc[both[key].idxmin()]
    P('| %s | %s | %s | %s | %s | %s | %s |' % (lab, clk(r.lock), r.config, pct(r.e_same), pct(r.t_same), pct(r.e_def), pct(r.t_def)))
for tol in [1.0, 1.05]:
    c = both[both.t_def <= tol]
    if len(c):
        r = c.loc[c.e_def.idxmin()]
        P('| lowest energy with time ≤ %.2fx default serial | %s | %s | %s | %s | %s | %s |' % (
            tol, clk(r.lock), r.config, pct(r.e_same), pct(r.t_same), pct(r.e_def), pct(r.t_def)))
# reference: plain serial at each clock vs default (from the alone rows)
P('\nFor reference, serial (taking turns on all SMs) at a locked clock vs default, for the same mix as the best row above:')
best = both.loc[both.e_def.idxmin()]
mix = d[(d.lock_mhz == best.lock) & (d.config == best.config)].iloc[0]
for l in locks:
    Ep, tp, Ed, td = unit(d[d.lock_mhz == l])
    Es = mix.prefill_layers * Ep + mix.decode_layers * Ed
    Ts = mix.prefill_layers * tp + mix.decode_layers * td
    Es0 = mix.prefill_layers * Ep0 + mix.decode_layers * Ed0
    Ts0 = mix.prefill_layers * tp0 + mix.decode_layers * td0
    P('- serial at %s: energy %s, time %s' % (clk(l), pct(Es / Es0), pct(Ts / Ts0)))
open('coloc_summary.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
print('\n-> coloc_summary.md')
