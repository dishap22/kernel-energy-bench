# Plain matplotlib figures for Eval 2 (Pragnya's part). Data: L40S CSVs in attention/results/day2 and block/results.
import sys, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else '/mnt/project-files'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})

# 1. attention ladder, S=4096, B4 H32 D64, no mask: energy per call
a = pd.concat([pd.read_csv(R + '/attention/results/day2/results.csv'), pd.read_csv(R + '/attention/results/day2/results_torch.csv')])
a = a[(a.N == 4096) & (a.D == 64) & (a.B == 4) & (a.causal == 0)].groupby('variant').energy_mJ.median()
names = [('A0_naive_unfused', 'A0 naive'), ('A1_tiled_gemm', 'A1 tiled GEMM'), ('A2_unfused_best', 'A2 + fast softmax'),
         ('A3_fused_row', 'A3 fused, per row'), ('A4_fused_tiled', 'A4 tiled (FA1)'), ('A5_wmma', 'A5 tensor cores (wmma)'),
         ('A6_mma_regs', 'A6 mma in registers'), ('A7_cp_async', 'A7 + cp.async'), ('A8_exp2', 'A8 + exp2'),
         ('A9_exp2_sync', 'A9 exp2, no cp.async'), ('torch_naive_fp16', 'PyTorch eager'), ('torch_flash_fp16', 'PyTorch flash'),
         ('torch_cudnn_fp16', 'PyTorch cuDNN')]
fig, ax = plt.subplots(figsize=(7, 4.6))
ys = list(range(len(names)))[::-1]
for y, (v, lab) in zip(ys, names):
    e = a[v] / 1000
    ax.barh(y, e, color='#4c72b0' if v.startswith('A') else '#999999', height=0.65)
    ax.text(e * 1.08, y, '%.1f' % e if e < 20 else '%.0f' % e, va='center', fontsize=10)
ax.set_yticks(ys); ax.set_yticklabels([n[1] for n in names])
ax.set_xscale('log'); ax.set_xlim(0.7, 300)
ax.set_xlabel('energy per call (J), log scale')
fig.tight_layout(); fig.savefig('attn_ladder.png', dpi=200)

# 2. clock lock on one layer: energy and time vs default
b = pd.read_csv(R + '/block/results/results_block.csv')
b = b[b.config == 'native']
fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
for ph, c in [('decode', '#4c72b0'), ('prefill', '#dd8452')]:
    g = b[b.phase == ph].copy()
    e0 = g[g.lock_mhz == 0].energy_mJ.iloc[0]; t0 = g[g.lock_mhz == 0].time_us.iloc[0]
    g = g[g.lock_mhz > 0].sort_values('lock_mhz')
    axs[0].plot(g.lock_mhz, 100 * (g.energy_mJ / e0 - 1), 'o-', color=c, label=ph)
    axs[1].plot(g.lock_mhz, 100 * (g.time_us / t0 - 1), 'o-', color=c, label=ph)
for ax, t in zip(axs, ['energy vs default clock (%)', 'time vs default clock (%)']):
    ax.axhline(0, color='#888', lw=0.8); ax.set_xlabel('locked SM clock (MHz)'); ax.set_ylabel(t)
    ax.set_xticks([900, 1200, 1500, 1800, 2100])
axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig('layer_clock.png', dpi=200)

# 3. co-location at 50/50: three settings
fig, ax = plt.subplots(figsize=(6, 3.2))
labs = ['taking turns\n(all 142 SMs)', 'both at once,\nshared SMs', 'both at once,\ndecode 32 / prefill 110']
E = [0, -6.5, -17.3]; T = [0, -7.9, -23.9]
x = range(3)
ax.bar([i - 0.18 for i in x], E, 0.36, color='#4c72b0', label='energy')
ax.bar([i + 0.18 for i in x], T, 0.36, color='#bbbbbb', label='time')
for i in x:
    if E[i]: ax.text(i - 0.18, E[i] - 1.2, '%.1f%%' % E[i], ha='center', va='top', fontsize=10)
    if T[i]: ax.text(i + 0.18, T[i] - 1.2, '%.1f%%' % T[i], ha='center', va='top', fontsize=10)
ax.axhline(0, color='#888', lw=0.8)
ax.set_xticks(list(x)); ax.set_xticklabels(labs); ax.set_ylim(-30, 3)
ax.set_ylabel('vs taking turns (%)'); ax.legend(frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig('coloc.png', dpi=200)

# 4. saving vs work mix
# numbers from block/results/mix_summary.md, 'Best setting per mix' (vs taking turns at default clock)
share = [10, 25, 50, 75, 90]
lock = [-16.9, -14.2, -7.1, -5.3, 0.0]     # taking turns, best locked clock
col = [-2.7, -9.4, -15.1, -11.2, -4.4]     # co-located, default clock, best SM split
both = [-17.0, -17.3, -15.2, -11.2, -4.4]  # best of anything
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(share, lock, 'o-', color='#dd8452', label='clock lock only')
ax.plot(share, col, 's-', color='#4c72b0', label='co-location only')
ax.plot(share, both, '^--', color='#555555', label='best of both')
ax.axhline(0, color='#888', lw=0.8)
ax.set_xticks(share); ax.set_xlabel('share of time spent in prefill (%)')
ax.set_ylabel('energy vs taking turns\nat default clock (%)'); ax.set_ylim(-20, 2)
ax.legend(frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig('mix.png', dpi=200)
