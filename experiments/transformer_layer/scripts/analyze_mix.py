#!/usr/bin/env python3
"""Summarise run_mix.sh output into mix_summary.md.  python3 scripts/analyze_mix.py [results_mix.csv]
Every setting at a given prefill share does the SAME work at every clock, so rows compare directly.
"""
import sys
import pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'results_mix.csv')
out = []
P = out.append
clk = lambda l: 'default' if l == 0 else '%d MHz' % l
pct = lambda x: '%+.1f%%' % (100 * (x - 1))
base = d[(d.lock_mhz == 0) & (d.config == 'serial')].set_index('prefill_share')
locks = sorted(d.lock_mhz.unique(), key=lambda c: (c != 0, -c))
P('# Co-location at fixed work mixes\n')
P('Prefill share = fraction of the taking-turns time spent in prefill. Each cell: energy · time vs taking turns on all SMs at the default clock (measured). ✗ = output mismatch.\n')
configs = ['serial', 'both_shared'] + sorted([c for c in d.config.unique() if c.startswith('split')], key=lambda c: int(c[7:]))
for l in locks:
    g = d[d.lock_mhz == l]
    P('## %s\n' % clk(l))
    P('| prefill share | ' + ' | '.join(configs) + ' |\n|' + '---|' * (len(configs) + 1))
    for f, h in g.groupby('prefill_share'):
        b = base.loc[f]
        cells = []
        for c in configs:
            r = h[h.config == c]
            if not len(r):
                cells.append('–'); continue
            r = r.iloc[0]
            cells.append('%s · %s%s' % (pct(r.energy_J / b.energy_J), pct(r.time_s / b.time_s), '' if r['pass'] else ' ✗'))
        P('| %.0f%% | %s |' % (100 * f, ' | '.join(cells)))
    P('')
P('## Best setting per mix (vs taking turns at default clock)\n')
P('| prefill share | best taking-turns clock | its energy · time | best co-located (any clock) | its energy · time | best co-located at default clock | its energy · time |\n|---|---|---|---|---|---|---|')
ok = d[d['pass'] == 1]
for f, h in ok.groupby('prefill_share'):
    b = base.loc[f]
    s = h[h.config == 'serial']; s = s.loc[s.energy_J.idxmin()]
    c = h[h.config != 'serial']; c1 = c.loc[c.energy_J.idxmin()]
    c0 = c[c.lock_mhz == 0]; c0 = c0.loc[c0.energy_J.idxmin()]
    P('| %.0f%% | %s | %s · %s | %s, %s | %s · %s | %s | %s · %s |' % (100 * f, clk(s.lock_mhz), pct(s.energy_J / b.energy_J), pct(s.time_s / b.time_s),
      clk(c1.lock_mhz), c1.config, pct(c1.energy_J / b.energy_J), pct(c1.time_s / b.time_s), c0.config, pct(c0.energy_J / b.energy_J), pct(c0.time_s / b.time_s)))
P('\nprefill_done_s / decode_done_s in the CSV show when each phase finished inside a co-located run (the other phase\'s SMs idle after that).')
open('mix_summary.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out)); print('\n-> mix_summary.md')
