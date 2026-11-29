# Genuine prediction test of "energy = cycles x energy per cycle under the cap":
# fit the power model ONLY on locked-clock runs, take each kernel's cycle count from its 2100 MHz locked run,
# then PREDICT the clock the 350 W cap will allow at default settings, the time and the energy. Compare with the default-clock runs.
import sys, numpy as np, pandas as pd
from scipy.optimize import nnls, brentq
exec(open(sys.argv[2]).read().split("print('rows'")[0])   # reuse loading + A from model_test.py
dl, d0 = A[A.lock != 0], A[A.lock == 0]
c_all = fit(dl)
LKO = len(sys.argv) > 3
cap = 350.0
out = []
for (w, N, v), g in d0.groupby(['workload', 'N', 'variant']):
    L = dl[(dl.workload == w) & (dl.N == N) & (dl.variant == v)]
    ref = L[L.lock == L.lock.max()]
    if not len(ref): continue
    c = fit(dl[dl.variant != v]) if LKO else c_all
    cyc = (ref.t * ref.f).median() * 1e6   # cycles per call from the highest locked clock
    cnts = g.iloc[0][FEAT].astype(float).values
    def P(f):  # f in MHz; t = cyc / (f*1e6)
        t = cyc / (f * 1e6)
        return c[0] + c[1] * f + (c[2:] * cnts / t).sum()
    fmax = 2520.0
    fp = fmax if P(fmax) <= cap else brentq(lambda f: P(f) - cap, 200, fmax)
    tp = cyc / (fp * 1e6); Ep = P(fp) * tp
    out.append({'workload': w, 'N': N, 'variant': v, 'f_meas': g.f.median(), 'f_pred': fp, 'E_meas': g.E.median() * 1e3, 'E_pred': Ep * 1e3})
O = pd.DataFrame(out); O['E_err%'] = (O.E_pred / O.E_meas - 1) * 100; O['f_err%'] = (O.f_pred / O.f_meas - 1) * 100
pd.set_option('display.width', 200); print(O.round(1).to_string(index=False))
print('\nkernels %d  |E err| median %.1f%%  max %.1f%%   |clock err| median %.1f%%' % (len(O), O['E_err%'].abs().median(), O['E_err%'].abs().max(), O['f_err%'].abs().median()))
# the headline ratio, predicted vs measured
for w, N in [('attn_d64', 4096), ('attn_d128_causal', 4096), ('attn_d128_causal', 2048), ('attn_d64', 2048)]:
    s = O[(O.workload == w) & (O.N == N)].set_index('variant')
    for a_, b_ in [('A10d_br128_x4', 'A9_exp2_sync'), ('A10d_br128_x4', 'torch_flash_fp16')]:
        if a_ in s.index and b_ in s.index:
            print('%-17s N=%d %s vs %s: predicted %+.1f%%  measured %+.1f%%' % (w, N, a_, b_, 100 * (s.E_pred[a_] / s.E_pred[b_] - 1), 100 * (s.E_meas[a_] / s.E_meas[b_] - 1)))
