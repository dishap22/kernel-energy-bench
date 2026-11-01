#!/usr/bin/env python3
"""Summarise run_block.sh output into block_summary.md.
   python3 scripts/analyze_block.py [results_block_kernels.csv] [results_block.csv]
Energy is TOTAL board energy per layer call (what a clock/SM decision actually costs), not net.
Policies, per phase:
  P0  default clock, all SMs                                   (measured, whole layer)
  P1  one locked clock for the whole run                       (measured, whole layer)
  P3  default clock, per-kernel SM count                       (measured, whole layer, best_tol*)
  P4  one locked clock + per-kernel SM count                   (measured, whole layer)
  P5  oracle per-kernel clock (needs a free, instant clock switch per kernel; from per-kernel rows)
  P5k oracle per-kernel clock AND SM count                     (from per-kernel rows)
  P2  per-phase clock: prefill and decode each at their own best clock, plus the ~46 ms
      nvidia-smi switch cost (printed as break-even, since it depends on how often phases alternate)
"""
import sys
import pandas as pd

kf = sys.argv[1] if len(sys.argv) > 1 else 'results_block_kernels.csv'
bf = sys.argv[2] if len(sys.argv) > 2 else 'results_block.csv'
K = pd.read_csv(kf)
Bk = pd.read_csv(bf)
SWITCH_MS = 46.0
out = []
P = out.append


def clk(l):
    return 'default' if l == 0 else '%d MHz' % l


def pct(x):
    return '%+.1f%%' % (100 * (x - 1))


for phase in [p for p in ['prefill', 'decode'] if p in set(Bk.phase)]:
    b = Bk[Bk.phase == phase].copy()
    k = K[K.phase == phase].copy()
    nat = b[b.config == 'native']
    if 0 not in set(nat.lock_mhz):
        continue
    E0 = float(nat[nat.lock_mhz == 0].energy_mJ.iloc[0])
    T0 = float(nat[nat.lock_mhz == 0].time_us.iloc[0])
    P('## %s (one layer)\n' % phase)
    P('Baseline P0 (default clock, all SMs): **%.1f mJ, %.0f µs** per layer, %.0f W, SM clock %.0f MHz.\n'
      % (E0, T0, nat[nat.lock_mhz == 0].power_W.iloc[0], nat[nat.lock_mhz == 0].sm_mhz.iloc[0]))

    # whole-layer table: rows = config, cols = clock
    b['cell'] = b.apply(lambda r: '%.1f mJ · %.0f µs%s' % (r.energy_mJ, r.time_us, '' if r['pass'] else ' ✗'), axis=1)
    piv = b.pivot_table(index='config', columns='lock_mhz', values='cell', aggfunc='first')
    cols = sorted(piv.columns, key=lambda c: (c != 0, -c))
    piv = piv[cols]
    P('### Whole layer, measured (total energy · time)\n')
    P('| config | ' + ' | '.join(clk(c) for c in cols) + ' |\n|' + '---|' * (len(cols) + 1))
    for cfg, r in piv.iterrows():
        P('| %s | %s |' % (cfg, ' | '.join('–' if pd.isna(r[c]) else r[c] for c in cols)))
    P('')

    # policies
    rows = []
    def add(name, r, note=''):
        rows.append((name, r.energy_mJ, r.time_us, note))
    add('P0 default', nat[nat.lock_mhz == 0].iloc[0])
    for tol in [1.02, 1.05, 1.10, 10]:
        c = nat[nat.time_us <= tol * T0]
        if len(c):
            r = c.loc[c.energy_mJ.idxmin()]
            add('P1 best single clock (time ≤ %s)' % ('any' if tol == 10 else '%.2fx' % tol), r, clk(r.lock_mhz))
    best = b[b.config.str.startswith('best') & (b.lock_mhz == 0) & (b['pass'] == 1)]
    for _, r in best.iterrows():
        add('P3 default clock + per-kernel SMs (%s)' % r.config, r)
    uni = b[b.config.str.startswith('uniform') & (b.lock_mhz == 0) & (b['pass'] == 1)]
    if len(uni):
        r = uni.loc[uni.energy_mJ.idxmin()]
        add('   default clock + one SM count for all (%s)' % r.config, r)
    for tol in [1.02, 1.05, 1.10, 10]:
        c = b[(b['pass'] == 1) & (b.time_us <= tol * T0)]
        if len(c):
            r = c.loc[c.energy_mJ.idxmin()]
            add('P4 best clock + any SM setting (time ≤ %s)' % ('any' if tol == 10 else '%.2fx' % tol), r,
                '%s, %s' % (clk(r.lock_mhz), r.config))

    # oracles from per-kernel rows (sum of kernels, scaled to the measured native layer so overheads cancel)
    kd = k[(k['pass'] == 1)]
    base = kd[(kd.mech == 'native') & (kd.lock_mhz == 0)].set_index('step')
    sumE0, sumT0 = base.energy_mJ.sum(), base.time_us.sum()
    P('Sum of per-kernel measurements at default clock: %.1f mJ, %.0f µs (whole layer measured: %.1f mJ, %.0f µs; '
      'the difference is launch gaps and caches shared between neighbouring kernels).\n' % (sumE0, sumT0, E0, T0))
    for label, sel in [('P5 oracle per-kernel clock', kd[kd.mech == 'native']), ('P5k oracle per-kernel clock + SMs', kd)]:
        for tol in [1.02, 1.10, 10]:
            pick = []
            for step, g in sel.groupby('step'):
                g = g[g.time_us <= tol * base.loc[step, 'time_us']]
                pick.append(g.loc[g.energy_mJ.idxmin()])
            pk = pd.DataFrame(pick)
            e, t = pk.energy_mJ.sum() / sumE0 * E0, pk.time_us.sum() / sumT0 * T0
            note = ', '.join('%s %s%s' % (r.step, clk(r.lock_mhz), '' if r.mech == 'native' else ' %s%d' % (r.mech, r.k_actual))
                             for _, r in pk.iterrows())
            rows.append(('%s (each kernel ≤ %s)' % (label, 'any' if tol == 10 else '%.2fx' % tol), e, t, note))
    P('### Policies (lower energy is better; time relative to P0)\n')
    P('| policy | energy mJ | vs P0 | time µs | vs P0 | setting |\n|---|---|---|---|---|---|')
    for name, e, t, note in rows:
        P('| %s | %.1f | %s | %.0f | %s | %s |' % (name, e, pct(e / E0), t, pct(t / T0), note))
    P('')

    # per-kernel breakdown at default clock
    P('### Per kernel at default clock\n')
    P('| kernel | time µs | energy mJ | share of E | W | MHz | GB/s | TFLOP/s | best SM setting (≤1.02x time) | E vs native |\n|---|---|---|---|---|---|---|---|---|---|')
    d0 = kd[kd.lock_mhz == 0]
    for step in base.sort_values('idx').index:
        r = base.loc[step]
        g = d0[(d0.step == step) & (d0.time_us <= 1.02 * r.time_us)]
        bst = g.loc[g.energy_mJ.idxmin()]
        P('| %s | %.1f | %.3f | %.0f%% | %.0f | %.0f | %.0f | %s | %s | %s |' % (
            step, r.time_us, r.energy_mJ, 100 * r.energy_mJ / sumE0, r.power_W, r.sm_mhz, r.bytes / r.time_us / 1e3,
            '%.0f' % (r.flops / r.time_us / 1e6) if r.flops > 0 else '–',
            'native' if bst.mech == 'native' else '%s %d' % (bst.mech, bst.k_actual), pct(bst.energy_mJ / r.energy_mJ)))
    P('')
    P('### Per kernel: energy vs clock (native launch, total mJ; ✓ = cheapest)\n')
    nv = kd[kd.mech == 'native']
    locks = sorted(nv.lock_mhz.unique(), key=lambda c: (c != 0, -c))
    P('| kernel | ' + ' | '.join(clk(c) for c in locks) + ' |\n|' + '---|' * (len(locks) + 1))
    for step in base.sort_values('idx').index:
        g = nv[nv.step == step].set_index('lock_mhz')
        m = g.energy_mJ.min()
        P('| %s | %s |' % (step, ' | '.join(
            ('%.3f%s · %.0fµs' % (g.loc[c, 'energy_mJ'], ' ✓' if g.loc[c, 'energy_mJ'] == m else '', g.loc[c, 'time_us']))
            if c in g.index else '–' for c in locks)))
    P('')

# P2: per-phase clocks with switch cost
ph = {}
for phase in ['prefill', 'decode']:
    n = Bk[(Bk.phase == phase) & (Bk.config == 'native')]
    if len(n) and 0 in set(n.lock_mhz):
        r0 = n[n.lock_mhz == 0].iloc[0]
        r = n.loc[n.energy_mJ.idxmin()]
        ph[phase] = (r0, r)
if len(ph) == 2:
    P('## P2: a different clock per phase\n')
    for phase, (r0, r) in ph.items():
        P('- %s: best clock %s saves %.2f mJ per layer (%s), time %s.' % (
            phase, clk(r.lock_mhz), r0.energy_mJ - r.energy_mJ, pct(r.energy_mJ / r0.energy_mJ), pct(r.time_us / r0.time_us)))
    P('- A clock switch through nvidia-smi takes about %.0f ms (measured on 31 Oct). At ~%.0f W idle that costs ~%.1f mJ '
      'and %.0f ms of stall per switch, so a phase must last long enough to win that back: prefill needs ≥ %.0f layers '
      'between switches, decode ≥ %.0f layers (≈ %.1f decode steps of a 32-layer model).\n' % (
          SWITCH_MS, ph['decode'][0].idle_W, SWITCH_MS * ph['decode'][0].idle_W,
          SWITCH_MS, *[max(1, SWITCH_MS * ph['decode'][0].idle_W / max(1e-9, ph[p][0].energy_mJ - ph[p][1].energy_mJ))
                       for p in ['prefill', 'decode']],
          max(1, SWITCH_MS * ph['decode'][0].idle_W / max(1e-9, ph['decode'][0].energy_mJ - ph['decode'][1].energy_mJ)) / 32))

open('block_summary.md', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
print('\n-> block_summary.md')
