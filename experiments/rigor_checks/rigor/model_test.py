import glob, re, sys, numpy as np, pandas as pd
from scipy.optimize import nnls
R = sys.argv[1]
fs = [f for f in sorted(glob.glob(R + '/*.csv')) if not f.split('/')[-1].startswith('check')]
E = pd.concat([pd.read_csv(f).assign(file=f.split('/')[-1]) for f in fs]); E = E[E.status == 'ok'].copy()
E['lock'] = E.sm_lock_mhz.fillna(0).astype(int)
def prof(name):
    d = pd.read_csv(R + f'/ncu/profile_{name}.csv')
    d['hmma'] = d['sm__inst_executed_pipe_tensor_op_hmma.sum']; d['smem'] = d['l1tex__data_pipe_lsu_wavefronts_mem_shared.sum']; d['tinst'] = d['warp_inst'] * 32
    return d
FEAT = ['dram_bytes', 'l2_bytes', 'tinst', 'hmma', 'smem']
cnt = {}
for name, wl in [('attn_ladder', 'attn_d64'), ('attn_a10_d64', 'attn_d64'), ('attn_a10', 'attn_d128_causal')]:
    for _, r in prof(name).iterrows(): cnt[(wl, r.N, r.variant)] = r[FEAT].to_dict()
rows = []
for _, x in E[E.workload.str.startswith('attn')].iterrows():
    k = (x.workload, x.N, x.variant)
    if k in cnt and not re.match(r'A[0-4]_', x.variant):
        rows.append({'workload': x.workload, 'N': x.N, 'variant': x.variant, 'lock': x.lock, 'P': x.avg_power_w, 'f': x.sm_mhz_mean, 't': x.time_per_call_s, 'E': x.energy_per_call_j, **cnt[k]})
A = pd.DataFrame(rows)
def X(d, feats=FEAT, clock=True):
    cols = [np.ones(len(d))] + ([d.f.values] if clock else []) + [d[n].values / d.t.values for n in feats]
    return np.c_[tuple(cols)]
def fit(tr, feats=FEAT, clock=True): return nnls(X(tr, feats, clock), tr.P.values)[0]
def err(c, te, feats=FEAT, clock=True): return (np.abs(X(te, feats, clock) @ c / te.P.values - 1) * 100)
def rep(label, e): print('%-62s n=%3d  median %5.1f%%  90th %5.1f%%  max %5.1f%%' % (label, len(e), np.median(e), np.percentile(e, 90), e.max()))
print('rows', len(A), 'default', (A.lock == 0).sum(), 'locked', (A.lock != 0).sum(), 'locks', sorted(A.lock.unique()))
print('\n-- in-sample')
rep('full model (in-sample)', err(fit(A), A))
cst = np.abs(A.P.mean() / A.P - 1) * 100; rep('baseline: constant power (mean)', cst)
rep('baseline: idle + clock only (P = a + b f)', err(fit(A, [], True), A, [], True))
rep('baseline: idle + clock + DRAM only', err(fit(A, ['dram_bytes'], True), A, ['dram_bytes'], True))
print('\n-- out of sample (fit on one part, predict the other)')
lovo = np.concatenate([err(fit(A[A.variant != v]), A[A.variant == v]) for v in A.variant.unique()])
rep('leave one kernel variant out', lovo)
lowo = np.concatenate([err(fit(A[A.workload != w]), A[A.workload == w]) for w in A.workload.unique()])
for w in A.workload.unique(): rep(f'  fit without {w}, predict it', err(fit(A[A.workload != w]), A[A.workload == w]))
rep('leave one workload (head dim / mask) out', lowo)
d0, dl = A[A.lock == 0], A[A.lock != 0]
rep('fit at default clock only -> predict locked clocks', err(fit(d0), dl))
rep('fit at locked clocks only -> predict default clock', err(fit(dl), d0))
rep('   same, constant-power baseline (locked mean -> default)', np.abs(dl.P.mean() / d0.P - 1) * 100)
for L in sorted(dl.lock.unique()):
    m = A.lock == L; rep(f'  leave clock {L} MHz out', err(fit(A[~m]), A[m]))
loco = np.concatenate([err(fit(A[A.lock != L]), A[A.lock == L]) for L in A.lock.unique()])
rep('leave one clock setting out (all)', loco)
c = fit(A)
print('\ncoef', np.round(c, 4))
# kernels never in the fit: decode + layer prefill, energy = model power x measured time
def get(w, v, N, lock=0):
    x = E[(E.workload == w) & (E.variant == v) & (E.N == N) & (E.lock == lock) & ~E.file.str.contains('_clk_')]
    return x.energy_per_call_j.median(), x.time_per_call_s.median(), x.sm_mhz_mean.median(), x.avg_power_w.median()
print('\n-- kernels never used in the fit')
for name, wl, N in [('layer_prefill', 'layer_prefill', 2048), ('decode', 'decode_gqa', 16384)]:
    try: d = prof(name)
    except FileNotFoundError: print('no profile', name); continue
    for _, r in d.iterrows():
        if 'N' in d.columns and r.N != N: continue
        e, t, f, p = get(wl, r.variant, N)
        if np.isnan(e): continue
        dd = pd.DataFrame([{**r[FEAT].to_dict(), 't': t, 'f': f}])
        pm = (X(dd) @ c)[0]
        print('  %-14s %-22s measured %8.1f mJ  model %8.1f mJ  (%+5.1f%%)   power meas %.0f W model %.0f W' % (wl, r.variant, e * 1e3, pm * t * 1e3, 100 * (pm / p - 1), p, pm))

print('\n-- cap rule: E = 350 W x measured time, every default-clock row of every workload')
D = E[(E.lock == 0) & ~E.file.str.contains('_clk_')].copy()

D['frac'] = D.reason_frac.fillna('{}').apply(lambda s: eval(s).get('SwPowerCap', 0) if s.startswith('{') else 0)
D['err'] = np.abs(350 * D.time_per_call_s / D.energy_per_call_j - 1) * 100
for w, g in D.groupby('workload'):
    print('  %-20s rows %3d  capped>50%% of samples %3d  cap-rule median err %5.1f%%  max %5.1f%%   power %.0f..%.0f W' % (w, len(g), (g.frac > 0.5).sum(), g.err.median(), g.err.max(), g.avg_power_w.min(), g.avg_power_w.max()))
g = D[D.frac > 0.5]; print('  capped rows (>50%% samples at SwPowerCap): %d of %d, median err %.1f%%, 90th %.1f%%' % (len(g), len(D), g.err.median(), np.percentile(g.err, 90)))

print('\n-- decode added to the fit (memory-bound rows, all clocks)')
dc = prof('decode'); dcnt = {r.variant: r[FEAT].to_dict() for _, r in dc.iterrows() if ('N' not in dc.columns or r.N == 16384)}
drows = []
for _, x in E[(E.workload == 'decode_gqa') & (E.N == 16384)].iterrows():
    if x.variant in dcnt:
        drows.append({'workload': 'decode_gqa', 'N': x.N, 'variant': x.variant, 'lock': x.lock, 'P': x.avg_power_w, 'f': x.sm_mhz_mean, 't': x.time_per_call_s, 'E': x.energy_per_call_j, **dcnt[x.variant]})
Dd = pd.DataFrame(drows); print('decode rows', len(Dd), 'locks', sorted(Dd.lock.unique()))
B2 = pd.concat([A, Dd])
rep('attention-only fit -> decode', err(fit(A), Dd))
rep('decode-only fit -> attention', err(fit(Dd), A))
rep('attention+decode fit, in-sample', err(fit(B2), B2))
lv = np.concatenate([err(fit(B2[B2.variant != v]), B2[B2.variant == v]) for v in B2.variant.unique()])
rep('attention+decode, leave one variant out', lv)
c2 = fit(B2); print('  coef: idle %.0f W, %.4f W/MHz, %.0f pJ/DRAM B, %.1f pJ/L2 B, %.1f pJ/thread inst, %.0f pJ/HMMA, %.0f pJ/smem wf' % (c2[0], c2[1], *(c2[2:] * 1e12)))
c1 = fit(A); print('  attention-only coef: idle %.0f W, %.4f W/MHz, %.0f pJ/DRAM B, %.1f pJ/L2 B, %.1f pJ/thread inst, %.0f pJ/HMMA, %.0f pJ/smem wf' % (c1[0], c1[1], *(c1[2:] * 1e12)))
