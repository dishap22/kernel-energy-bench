# Plain matplotlib figures for the Eval 3 final run (Pragnya's part, measured with Disha's kernel-energy-bench).
# Usage: python3 make_figs_final.py /path/to/out_keb        (the folder inside keb_results_L40S.tgz)
# Needs pandas, numpy, scipy, matplotlib. Writes the PNGs next to this script and prints the numbers behind them.
import glob, os, re, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import nnls

R = sys.argv[1] if len(sys.argv) > 1 else 'out_keb'
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, LBLUE, DBLUE, GREY, LGREY, RED = '#4c72b0', '#9fb7dc', '#2b4f8a', '#999999', '#cccccc', '#c44e52'
def save(fig, name, rect=None): fig.tight_layout(rect=rect); fig.savefig(os.path.join(OUT, name), dpi=200); plt.close(fig); print('wrote', name)

# ------------------------------------------------------------ energy rows (keb's CSVs)
fs = [f for f in sorted(glob.glob(R + '/*.csv')) if not os.path.basename(f).startswith('check')]
E = pd.concat([pd.read_csv(f).assign(file=os.path.basename(f)) for f in fs])
E = E[E.status == 'ok'].copy()
E['lock'] = E.sm_lock_mhz.fillna(0).astype(int)
def med(d, by=('workload', 'lock', 'M', 'N', 'variant')):
    return d.groupby(list(by)).agg(E=('energy_per_call_j', 'median'), t=('time_per_call_s', 'median'),
                                   P=('avg_power_w', 'median'), f=('sm_mhz_mean', 'median')).reset_index()
main = med(E[~E.file.str.contains('_clk_')])
def get(w, v, N, M=None, lock=0, d=None):
    d = main if d is None else d
    x = d[(d.workload == w) & (d.variant == v) & (d.N == N) & (d.lock == lock)]
    if M is not None: x = x[x.M == M]
    return x.iloc[0]

# ------------------------------------------------------------ ncu rows (keb's profile csvs)
NC = R + '/ncu/'
def prof(name):
    d = pd.read_csv(NC + f'profile_{name}.csv')
    d['hmma'] = d['sm__inst_executed_pipe_tensor_op_hmma.sum']
    d['smem'] = d['l1tex__data_pipe_lsu_wavefronts_mem_shared.sum']
    d['tinst'] = d['warp_inst'] * 32
    return d

# ------------------------------------------------------------ 1. energy model from counters (attention, all clocks)
FEAT = ['dram_bytes', 'l2_bytes', 'tinst', 'hmma', 'smem']
cnt = {}
for name, wl in [('attn_ladder', 'attn_d64'), ('attn_a10_d64', 'attn_d64'), ('attn_a10', 'attn_d128_causal')]:
    for _, r in prof(name).iterrows():
        cnt[(wl, r.N, r.variant)] = r[FEAT].to_dict()
rows = []
for _, x in E[E.workload.str.startswith('attn')].iterrows():
    k = (x.workload, x.N, x.variant)
    if k in cnt and not re.match(r'A[0-4]_', x.variant):
        rows.append({'workload': x.workload, 'N': x.N, 'variant': x.variant, 'lock': x.lock, 'P': x.avg_power_w,
                     'f': x.sm_mhz_mean, 't': x.time_per_call_s, 'E': x.energy_per_call_j, **cnt[k]})
A = pd.DataFrame(rows)
def X(d): return np.c_[np.ones(len(d)), d.f, *[d[n] / d.t for n in FEAT]]
coef, _ = nnls(X(A), A.P.values)
A['P_model'] = X(A) @ coef
err = (A.P_model / A.P - 1).abs() * 100
lovo = []
for v in A.variant.unique():
    m = A.variant == v; c2, _ = nnls(X(A[~m]), A[~m].P.values); lovo += list((X(A[m]) @ c2 / A[m].P - 1).abs() * 100)
print('MODEL  P = %.0f W + %.4f W/MHz * f + %.0f pJ/DRAM byte + %.1f pJ/L2 byte + %.1f pJ/thread instruction + %.0f pJ/HMMA + %.0f pJ/smem wavefront'
      % (coef[0], coef[1], coef[2] * 1e12, coef[3] * 1e12, coef[4] * 1e12, coef[5] * 1e12, coef[6] * 1e12))
print('       %d measurements, median error %.1f%%, max %.1f%%, leave-one-variant-out median %.1f%%' % (len(A), err.median(), err.max(), np.median(lovo)))
def parts(d):
    p = pd.DataFrame({'idle + leakage': coef[0] * d.t, 'clock tree': coef[1] * d.f * d.t})
    for i, (n, lab) in enumerate(zip(FEAT, ['DRAM', 'L2', 'instructions', 'tensor cores', 'shared memory'])):
        p[lab] = coef[2 + i] * d[n]
    return p

# out-of-sample check: the whole prefill layer (cuBLAS GEMMs + our kernels), never used in the fit
lp = prof('layer_prefill')
oos = []
for _, r in lp.iterrows():
    x = get('layer_prefill', r.variant, 2048)
    d = pd.DataFrame([{**r[FEAT].to_dict(), 't': x.t, 'f': x.f}])
    oos.append((r.variant, x.E, parts(d).sum(axis=1).iloc[0]))
for v, e, p in oos: print('  out of sample: layer_prefill %-22s measured %.0f mJ, model %.0f mJ (%+.1f%%)' % (v, e * 1e3, p * 1e3, 100 * (p / e - 1)))

fig, ax = plt.subplots(figsize=(5.2, 4.6))
dl = A[A.lock == 0]; lk = A[A.lock != 0]
ax.scatter(lk.P, lk.P_model, s=14, color=LBLUE, label='locked clock (1200-2100 MHz)')
ax.scatter(dl.P, dl.P_model, s=14, color=BLUE, label='default clock (power-capped)')
ax.plot([150, 380], [150, 380], color=GREY, lw=1)
ax.set_xlabel('measured power (W)'); ax.set_ylabel('power from counters (W)')
ax.set_title('Attention: power predicted from ncu counts\nmedian error %.1f%%, %d runs' % (err.median(), len(A)), fontsize=11)
ax.legend(frameon=False, fontsize=9, loc='upper left'); save(fig, 'f1_model_fit.png')

# ------------------------------------------------------------ 2. where the joules go: A9 vs A10d vs flash vs cuDNN
sel = [('A9_exp2_sync', 'A9'), ('A10d_br128_x4', 'A10d'), ('torch_flash_fp16', 'PyTorch flash'), ('torch_cudnn_fp16', 'cuDNN')]
cols = {'idle + leakage': LGREY, 'clock tree': GREY, 'DRAM': '#dd8452', 'L2': RED, 'instructions': LBLUE, 'tensor cores': BLUE, 'shared memory': DBLUE}
fig, axs = plt.subplots(1, 2, figsize=(10, 5.2))
for ax, (w, N, title) in zip(axs, [('attn_d64', 4096, 'D=64, S=4096'), ('attn_d128_causal', 4096, 'D=128 causal, S=4096')]):
    d = A[(A.lock == 0) & (A.workload == w) & (A.N == N)].groupby('variant').median(numeric_only=True)
    d = d.loc[[v for v, _ in sel]]
    p = parts(d) * 1e3
    bottom = np.zeros(len(p))
    for c in cols:
        ax.bar(range(len(p)), p[c].values, bottom=bottom, color=cols[c], label=c, width=0.65); bottom += p[c].values
    for i, v in enumerate(d.index):
        ax.text(i, bottom[i] + 15, '%.0f mJ\n%.0f MHz' % (d.loc[v, 'E'] * 1e3, d.loc[v, 'f']), ha='center', fontsize=8.5)
    ax.set_xticks(range(len(p))); ax.set_xticklabels([l for _, l in sel]); ax.set_title(title, fontsize=11)
    ax.set_ylim(0, bottom.max() * 1.18); ax.set_ylabel('energy per call (mJ)')
    print('  parts', title); print((p.round(0)).to_string())
h, l = axs[1].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], frameon=False, fontsize=8.5, ncol=7, loc='lower center', bbox_to_anchor=(0.5, 0.0))
save(fig, 'f2_attention_parts.png', rect=[0, 0.06, 1, 1])

# ------------------------------------------------------------ 3. cycles x energy per cycle (same power, different clock)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ladder = ['A6_mma_regs', 'A8_exp2', 'A9_exp2_sync', 'A10a_async_half', 'A10b_ldsm_x4', 'A10c_br128', 'A10d_br128_x4', 'A10e_all', 'torch_flash_fp16', 'torch_cudnn_fp16']
pa = prof('attn_a10_d64'); pl = prof('attn_ladder')
pts = []
for v in ladder:
    x = main[(main.workload == 'attn_d64') & (main.N == 4096) & (main.variant == v) & (main.lock == 0)]
    if not len(x): continue
    x = x.iloc[0]; cyc = x.t * x.f * 1e6
    pts.append((v, cyc / 1e6, x.E / cyc * 1e9, x.E * 1e3, x.f))
for v, c, e, en, f in pts:
    ax.scatter(c, e, color=GREY if v.startswith('torch') else BLUE, s=30)
    lab = v.split('_')[0] if not v.startswith('torch') else ('flash' if 'flash' in v else 'cuDNN')
    off = {'A10a': (-6, -13), 'A10b': (-38, 4), 'A8': (5, 1)}.get(lab, (4, 3))
    ax.annotate(lab, (c, e), xytext=off, textcoords='offset points', fontsize=9)
cc = np.linspace(4.3, 8.6, 50)
for en in (1000, 1300, 1600):
    ax.plot(cc, en * 1e-3 / (cc * 1e6) * 1e9, color=LGREY, lw=0.8)
    ax.text(cc[-1], en * 1e-3 / (cc[-1] * 1e6) * 1e9, ' %d mJ' % en, fontsize=8, color=GREY, va='center')
ax.set_xlabel('cycles per call (millions)'); ax.set_ylabel('energy per cycle (nJ)')
ax.set_title('D=64, S=4096, all at the 350 W cap: energy = cycles x energy per cycle', fontsize=10.5)
save(fig, 'f3_cycles_vs_energy_per_cycle.png')
for v, c, e, en, f in pts: print('  %-18s %.2f M cycles  %.0f nJ/cycle  %.0f mJ  %.0f MHz' % (v, c, e, en, f))

# ------------------------------------------------------------ 4. decode ladder: bytes and energy
pdec = prof('decode').set_index('variant')
dv = [('D0_unfused', 'D0 unfused'), ('D1_fused_warp', 'D1 fused'), ('D2_fused_vec', 'D2 16-B loads'), ('D4_gqa', 'D4 GQA reuse'),
      ('D6_unroll2', 'D6 unroll'), ('D5_fp8_kv', 'D5 fp8 cache'), ('D7_fp8_unroll2', 'D7 fp8 + unroll'), ('torch_sdpa_fp16', 'PyTorch SDPA')]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
ys = list(range(len(dv)))[::-1]
for y, (v, lab) in zip(ys, dv):
    x = get('decode_gqa', v, 16384)
    axs[0].barh(y, x.E * 1e3, color=GREY if v.startswith('torch') else BLUE, height=0.65)
    axs[0].text(x.E * 1e3 + 15, y, '%.0f' % (x.E * 1e3), va='center', fontsize=9)
    axs[1].barh(y + 0.17, pdec.loc[v, 'l2_bytes'] / 1e6, color=LBLUE, height=0.32, label='L2' if y == ys[0] else None)
    axs[1].barh(y - 0.17, pdec.loc[v, 'dram_bytes'] / 1e6, color=DBLUE, height=0.32, label='DRAM' if y == ys[0] else None)
    axs[1].text(pdec.loc[v, 'dram_bytes'] / 1e6 + 40, y - 0.17, '%.0f%% of peak BW' % pdec.loc[v, 'dram_throughput_pct'], va='center', fontsize=8)
axs[0].set_yticks(ys); axs[0].set_yticklabels([l for _, l in dv]); axs[0].set_xlabel('energy per call (mJ)')
axs[0].set_title('decode, 16 seqs x 16384 tokens, GQA 32/8', fontsize=11)
axs[1].set_xlabel('bytes moved per call (MB, ncu)'); axs[1].legend(frameon=False, fontsize=9, loc='lower right')
save(fig, 'f4_decode.png')

# ------------------------------------------------------------ 5. softmax block size: rows in flight vs L2
ps = prof('softmax_blk')
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for k, (v, lab) in enumerate([('S3_block_shfl', 'S3 fp32'), ('S8_fp16_io', 'S8 fp16')]):
    xs, dram, en = [], [], []
    for b in (256, 512, 1024):
        r = ps[(ps.variant == f'{v}/b{b}') & (ps.N == 32768)].iloc[0]
        xs.append(b); dram.append(r.dram_x_min); en.append(get('softmax', f'{v}/b{b}', 32768).E * 1e3)
    axs[0].plot(xs, dram, 'o-', color=[BLUE, GREY][k], label=lab); axs[1].plot(xs, en, 'o-', color=[BLUE, GREY][k], label=lab)
for ax in axs: ax.set_xscale('log', base=2); ax.set_xticks([256, 512, 1024]); ax.set_xticklabels(['256', '512', '1024']); ax.set_xlabel('threads per block (one row per block)')
axs[0].set_ylabel('DRAM bytes / minimum'); axs[0].set_title('2048 rows x 32768: DRAM traffic', fontsize=11)
axs[1].set_ylabel('energy per call (mJ)'); axs[1].set_title('energy', fontsize=11); axs[1].legend(frameon=False)
save(fig, 'f5_softmax_blocks.png')

# ------------------------------------------------------------ 6. co-location timeline (nsys)
def tl(w):
    k = pd.read_csv(R + f'/nsys/{w}_csv/kernels.csv'); n = pd.read_csv(R + f'/nsys/{w}_csv/nvtx.csv')
    g = pd.read_csv(R + f'/nsys/{w}_csv/gpu_metrics_1ms.csv').pivot_table(index='ms', columns='metric', values='mean')
    c = g['GPC Clock Frequency [MHz]'].copy(); c[c < 0] += 2 ** 32; c = c / 1e6; c[(c < 200) | (c > 2600)] = np.nan
    g['clk'] = c
    n['grp'] = (n.text != n.text.shift()).cumsum()
    win = n.groupby('grp').agg(text=('text', 'first'), start=('start_us', 'min'), end=('end_us', 'max'), cnt=('text', 'size'))
    return k, g, win[win.cnt > 20].reset_index(drop=True)
def is_dec(s): return s.startswith('k_dec') or s.startswith('k_append') or s.startswith('splitK') or 'gemm_fp16_128x64' in s
k, g, win = tl('coloc')
fig, axs = plt.subplots(3, 2, figsize=(11, 5.2), sharex='col', gridspec_kw={'height_ratios': [1.1, 1, 1]})
summ = {}
for j, lab in enumerate(['serial', 'split_d32']):
    r = win[win.text.str.contains(lab)].iloc[1]
    kk = k[(k.start_us >= r.start) & (k.start_us <= r.end)]
    t0 = kk.start_us.min() + 0.5 * (kk.start_us.max() - kk.start_us.min()); t1 = t0 + 80000
    kk = kk.sort_values('start_us').reset_index(drop=True)
    # serial: one stream. A decode layer is exactly 11 kernels starting with a short k_perm followed by k_dec.
    dec_mask = np.zeros(len(kk), bool)
    for i in range(len(kk) - 1):
        if kk.loc[i, 'name'].startswith('k_perm') and kk.loc[i + 1, 'name'].startswith('k_dec'): dec_mask[i:i + 11] = True
    kk['dec'] = dec_mask
    seg = kk[(kk.end_us >= t0) & (kk.start_us <= t1)]
    ax = axs[0, j]
    for _, q in seg.iterrows():
        dec = q['dec'] if lab == 'serial' else (q.stream == seg.stream.value_counts().index[0])
        ax.broken_barh([((q.start_us - t0) / 1e3, (q.end_us - q.start_us) / 1e3)], (0.1 if dec else 1.1, 0.8), color=DBLUE if dec else RED)
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(['decode', 'prefill']); ax.set_ylim(0, 2)
    ax.set_title({'serial': 'taking turns (all 142 SMs)', 'split_d32': 'co-located: decode on 32 SMs, prefill on 110'}[lab], fontsize=11)
    gg = g.loc[int(t0 / 1000):int(t1 / 1000)]; tt = gg.index.values - t0 / 1000
    for i, (col, yl, color) in enumerate([('DRAM Read Bandwidth [Throughput %]', 'DRAM read\n(% of peak)', DBLUE),
                                          ('Tensor Active [Throughput %]', 'tensor cores\n(% active)', RED)]):
        a = axs[1 + i, j]; a.plot(tt, gg[col].values, color=color, lw=1)
        a.set_ylabel(yl, fontsize=9); a.set_ylim(0, 100)
    full = g.loc[int((r.start + 0.2 * (r.end - r.start)) / 1000):int(r.end / 1000)]
    summ[lab] = {c: full[c].mean() for c in ['DRAM Read Bandwidth [Throughput %]', 'Tensor Active [Throughput %]', 'SMs Active [Throughput %]']}
    axs[2, j].set_xlabel('time (ms), 80 ms excerpt')
save(fig, 'f6_coloc_timeline.png')
for lab, s in summ.items(): print('  timeline %-10s DRAM %.0f%%  tensor %.0f%%  SMs active %.0f%%' % (lab, *s.values()))

# ------------------------------------------------------------ 7. where the time goes in one layer (ncu per kernel)
sys.path.insert(0, os.environ.get('KEB', os.path.expanduser('~/kernel-energy-bench')))
def kernels(dirname, cfg):
    from scripts.profile import read_ncu_csv
    ks = read_ncu_csv(f'{NC}{dirname}/{cfg}.csv'); per = len(ks) // 3
    return [(q['kernel_name'], q['gpu__time_duration.sum']) for q in ks[:per]]
def klass(nm):
    if 'k_mma' in nm: return 'attention'
    if 'k_dec' in nm: return 'attention'
    if 'gemm' in nm or 'cutlass' in nm or 'splitK' in nm: return 'GEMMs (cuBLAS)'
    return 'row ops + permutes'
try:
    fig, ax = plt.subplots(figsize=(8, 3.0))
    bars = [('prefill, unfused', 'layer_prefill', 'unfused_A9__4x2048__default'), ('prefill, fused + A10d', 'layer_prefill', 'fused_A10d_br128_x4__4x2048__default'),
            ('decode, D4', 'layer_decode', 'D4_gqa__16x4096__default'), ('decode, D7 fp8', 'layer_decode', 'D7_fp8_unroll2__16x4096__default')]
    kc = {'GEMMs (cuBLAS)': BLUE, 'attention': RED, 'row ops + permutes': LGREY}
    for i, (lab, dn, cfg) in enumerate(bars):
        ks = kernels(dn, cfg); tot = sum(t for _, t in ks); left = 0
        sh = {c: sum(t for n_, t in ks if klass(n_) == c) for c in kc}
        for c in kc:
            ax.barh(i, 100 * sh[c] / tot, left=left, color=kc[c], label=c if i == 0 else None, height=0.6)
            if sh[c] / tot > 0.06: ax.text(left + 50 * sh[c] / tot, i, '%.0f%%' % (100 * sh[c] / tot), ha='center', va='center', fontsize=8.5, color='white' if c != 'row ops + permutes' else 'black')
            left += 100 * sh[c] / tot
        ax.text(101, i, '%.1f ms, %d kernels' % (tot * 1e3, len(ks)), va='center', fontsize=8.5)
    ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars]); ax.invert_yaxis(); ax.set_xlim(0, 125)
    ax.set_xlabel('share of GPU time in one layer call (ncu)'); ax.legend(frameon=False, fontsize=8.5, ncol=3, loc='upper center', bbox_to_anchor=(0.4, -0.25)); ax.set_xticks(range(0, 101, 20))
    save(fig, 'f7_layer_breakdown.png')
except Exception as e:
    print('f7 skipped (needs the keb scripts.profile on sys.path, set KEB=...):', e)

# ------------------------------------------------------------ 8. clocks: memory-bound vs compute-bound vs capped
clk = med(E[E.file.str.contains('_clk_')])
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for v, lab, c in [('D4_gqa', 'decode D4 (fp16 cache)', BLUE), ('D7_fp8_unroll2', 'decode D7 (fp8 cache)', DBLUE), ('torch_sdpa_fp16', 'decode PyTorch', GREY)]:
    d = clk[(clk.workload == 'decode_gqa') & (clk.variant == v)].sort_values('lock')
    base = d[d.lock == 0].E.iloc[0]; dd = d[d.lock > 0]
    axs[0].plot(dd.lock, 100 * (dd.E / base - 1), 'o-', color=c, label=lab)
for v, lab, c in [('A10d_br128_x4', 'attention A10d', RED), ('torch_cudnn_fp16', 'attention cuDNN', GREY)]:
    d = clk[(clk.workload == 'attn_d128_causal') & (clk.variant == v)].sort_values('lock')
    base = d[d.lock == 0].E.iloc[0]; dd = d[d.lock > 0]
    axs[0].plot(dd.lock, 100 * (dd.E / base - 1), 's--', color=c, label=lab)
axs[0].axhline(0, color=LGREY, lw=1); axs[0].set_xlabel('locked SM clock (MHz)'); axs[0].set_ylabel('energy vs default clock (%)')
axs[0].legend(frameon=False, fontsize=8.5); axs[0].set_title('who gains from a lower clock', fontsize=11)
for v, lab, c in [('D4_gqa', 'D4', BLUE), ('D7_fp8_unroll2', 'D7 fp8', DBLUE)]:
    d = clk[(clk.workload == 'decode_gqa') & (clk.variant == v) & (clk.lock > 0)].sort_values('lock')
    axs[1].plot(d.lock, d.t * 1e6, 'o-', color=c, label=lab)
axs[1].set_xlabel('locked SM clock (MHz)'); axs[1].set_ylabel('time per call (µs)'); axs[1].legend(frameon=False)
axs[1].set_title('decode time: fp16 flat (DRAM-bound), fp8 not', fontsize=11)
save(fig, 'f8_clocks.png')

# ------------------------------------------------------------ 9. the stack: one serving step, 1 prefill + 12 decode layers
c1 = main[(main.workload == 'coloc') & (main.N == 12)].set_index('variant'); c2 = main[(main.workload == 'coloc_stacked') & (main.N == 12)].set_index('variant')
steps = [('plain kernels\ntaking turns', c1.loc['serial_D4']), ('fused prefill + A10d,\nfp8 decode, taking turns', c2.loc['serial_D7']),
         ('... + co-located\n(decode on 32 SMs)', c2.loc['split_d32_D7'])]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
b0 = steps[0][1].E
for i, (lab, x) in enumerate(steps):
    ax.bar(i, x.E * 1e3, color=[GREY, BLUE, DBLUE][i], width=0.6)
    ax.text(i, x.E * 1e3 + 150, '%.1f J  (%+.0f%%)\n%.1f ms' % (x.E, 100 * (x.E / b0 - 1), x.t * 1e3), ha='center', fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in steps], fontsize=9.5); ax.set_ylabel('energy per step (mJ)')
ax.set_ylim(0, b0 * 1e3 * 1.25); ax.set_title('1 prefill layer (4x2048) + 12 decode layers (16x4096), same work', fontsize=10.5)
save(fig, 'f9_stack.png')
json.dump({'coef': coef.tolist(), 'model_median_err_pct': float(err.median()), 'lovo_median_pct': float(np.median(lovo))}, open(os.path.join(OUT, 'model.json'), 'w'))
