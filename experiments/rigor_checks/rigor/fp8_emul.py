# CPU emulation of D5/D7's fp8 KV cache: e4m3fn, no scale, round-to-nearest-even, saturating at +-448.
import torch, math
torch.manual_seed(0)
def f8(x): return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.float64)
def norm_err(got, ref): return ((got - ref).abs().max() / ref.abs().max()).item()
def attn(q, k, v, g):
    k = k.repeat_interleave(g, 1); v = v.repeat_interleave(g, 1)
    s = torch.einsum('bhld,bhd->bhl', k, q) / math.sqrt(q.shape[-1])
    return torch.einsum('bhl,bhld->bhd', torch.softmax(s, -1), v)
# 1) reproduce the GPU metric: decode_gqa B=16, Hq 32, Hkv 8, L 4096, D 128, N(0,1) fp16 data
B, Hq, Hkv, L, D = 16, 32, 8, 4096, 128
q = torch.randn(B, Hq, D).half().double(); k = torch.randn(B, Hkv, L, D).half().double(); v = torch.randn(B, Hkv, L, D).half().double()
r16 = attn(q, k, v, 4); r8 = attn(q, f8(k), f8(v), 4)
print('repro N(0,1), L=4096: norm err fp8 vs fp16 cache = %.4f (GPU measured 0.0374)' % norm_err(r8, r16))
cos = torch.nn.functional.cosine_similarity(r8.flatten(1), r16.flatten(1)).min().item()
print('   min cosine similarity per sequence %.5f; rel L2 err %.4f' % (cos, ((r8 - r16).norm() / r16.norm()).item()))
# 2) element-wise relative error of the cast vs data magnitude (why "no scale" matters)
print('\nsigma   rel RMS elem err   frac flushed to 0   frac saturated')
for s in [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 10, 100, 300]:
    x = torch.randn(2_000_000, dtype=torch.float64) * s; y = f8(x)
    print('%-7g %8.4f %16.4f %16.5f' % (s, ((y - x).norm() / x.norm()).item(), (y == 0).double().mean().item() - (x == 0).double().mean().item(), (x.abs() > 448).double().mean().item()))
# 3) attention output with peaked attention (realistic: q correlated with a few keys) and small V
print('\npeaked attention (q aligned to 8 keys, logits ~ +6), V scale sweep, B=2 L=4096')
B = 2
for sv in [0.01, 0.03, 0.1, 1]:
    q = torch.randn(B, Hq, D, dtype=torch.float64); k = torch.randn(B, Hkv, L, D, dtype=torch.float64)
    idx = torch.randint(L, (8,))
    k[:, :, idx] += 0.5 * q.view(B, Hkv, 4, D).mean(2)[:, :, None, :]
    v = torch.randn(B, Hkv, L, D, dtype=torch.float64) * sv
    q, k, v = q.half().double(), k.half().double(), v.half().double()
    r16 = attn(q, k, v, 4); r8 = attn(q, f8(k), f8(v), 4)
    print('  V sigma %-5g rel L2 err %.4f  norm err %.4f' % (sv, ((r8 - r16).norm() / r16.norm()).item(), norm_err(r8, r16)))
