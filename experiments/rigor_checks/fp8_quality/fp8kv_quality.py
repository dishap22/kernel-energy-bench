# Does our fp8 KV cache (D5/D7: e4m3fn, NO scale, round-to-nearest-even, saturate at +-448) hurt a REAL model?
# Emulates exactly that rounding on every key (after RoPE) and value of a Hugging Face Llama model, then reports
#   1. perplexity, fp16 cache vs fp8 cache, on WikiText-2 test (or --text FILE)
#   2. greedy generation: how many of 128 new tokens match the fp16-cache run, per prompt
#   3. real K/V magnitudes per layer (share below e4m3's smallest normal 2^-6, share above 448)
# Usage (GPU server, ~10 min on L40S for 7B):  python3 fp8kv_quality.py --model NousResearch/Llama-2-7b-hf
# Needs torch, transformers (and pandas+pyarrow for the WikiText parquet, or pass --text a plain-text file).
import argparse, json, math, sys, time, urllib.request, io
import torch
import transformers.models.llama.modeling_llama as ml
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='NousResearch/Llama-2-7b-hf')
ap.add_argument('--text', default=None)
ap.add_argument('--ctx', type=int, default=2048)
ap.add_argument('--windows', type=int, default=40)
ap.add_argument('--gen', type=int, default=128)
ap.add_argument('--out', default='fp8kv_quality.json')
ap.add_argument('--random-init', action='store_true', help='tiny random model, only to test this script')
a = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
dt = torch.float16 if dev == 'cuda' else torch.float32

def f8(x): return x.clamp(-448, 448).to(torch.float8_e4m3fn).to(x.dtype)
MODE = {'fp8': False, 'stats': None}
_rope = ml.apply_rotary_pos_emb
def rope_hook(q, k, cos, sin, *args, **kw):
    q, k = _rope(q, k, cos, sin, *args, **kw)
    if MODE['stats'] is not None: MODE['stats'].append(('k', k.detach()))
    return q, (f8(k) if MODE['fp8'] else k)
ml.apply_rotary_pos_emb = rope_hook
def v_hook(mod, inp, out):
    if MODE['stats'] is not None: MODE['stats'].append(('v', out.detach()))
    return f8(out) if MODE['fp8'] else out

if a.random_init:
    from transformers import LlamaConfig
    cfg = LlamaConfig(vocab_size=32000, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2)
    model = AutoModelForCausalLM.from_config(cfg).to(dev, dt); tok = None
else:
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev)
model.eval()
for layer in model.model.layers: layer.self_attn.v_proj.register_forward_hook(v_hook)

# ---- text
if a.random_init: ids = torch.randint(32000, (1, a.ctx * 2))
else:
    if a.text: txt = open(a.text, encoding='utf-8').read()
    else:
        import pandas as pd
        url = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet'
        txt = '\n\n'.join(pd.read_parquet(io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))['text'])
    ids = tok(txt, return_tensors='pt').input_ids
nw = min(a.windows, ids.shape[1] // a.ctx)
res = {'model': a.model, 'ctx': a.ctx, 'windows': nw, 'device': torch.cuda.get_device_name() if dev == 'cuda' else 'cpu'}

@torch.no_grad()
def ppl(fp8):
    MODE['fp8'] = fp8; nll = 0.0; n = 0
    for w in range(nw):
        x = ids[:, w * a.ctx:(w + 1) * a.ctx].to(dev)
        lo = model(x).logits.float()
        l = torch.nn.functional.cross_entropy(lo[0, :-1], x[0, 1:], reduction='sum')
        nll += l.item(); n += a.ctx - 1
    return math.exp(nll / n)
t0 = time.time()
res['ppl_fp16_cache'] = ppl(False); res['ppl_fp8_cache'] = ppl(True)
res['ppl_change_pct'] = 100 * (res['ppl_fp8_cache'] / res['ppl_fp16_cache'] - 1)
print('perplexity fp16 cache %.4f  fp8 cache %.4f  (%+.2f%%)' % (res['ppl_fp16_cache'], res['ppl_fp8_cache'], res['ppl_change_pct']), flush=True)

# ---- K/V magnitudes on one window
MODE['fp8'] = False; MODE['stats'] = []
with torch.no_grad(): model(ids[:, :a.ctx].to(dev))
st = {}
for i in range(0, len(MODE['stats']), 2):
    for kind, t in MODE['stats'][i:i + 2]:
        t = t.float().abs(); L = i // 2
        st.setdefault(kind, []).append({'layer': L, 'rms': t.pow(2).mean().sqrt().item(), 'max': t.max().item(),
                                        'below_min_normal': (t < 2 ** -6).float().mean().item(), 'above_448': (t > 448).float().mean().item()})
MODE['stats'] = None
res['kv_stats'] = st
for kind in ('k', 'v'):
    s = st[kind]
    print('%s: rms %.3g..%.3g, max %.3g, share below 2^-6 (subnormal in e4m3) %.1f..%.1f%%, above 448 %.4f%%' % (
        kind.upper(), min(x['rms'] for x in s), max(x['rms'] for x in s), max(x['max'] for x in s),
        100 * min(x['below_min_normal'] for x in s), 100 * max(x['below_min_normal'] for x in s), 100 * max(x['above_448'] for x in s)))

# ---- greedy generation agreement (decode really reads the cache here)
prompts = ['The capital of France is', 'def fibonacci(n):', 'In 1905, Albert Einstein published', 'The key idea of FlashAttention is'] if tok else [None] * 2
res['gen'] = []
for p in prompts:
    x = (tok(p, return_tensors='pt').input_ids if tok else ids[:, :16]).to(dev)
    outs = []
    for fp8 in (False, True):
        MODE['fp8'] = fp8
        with torch.no_grad(): outs.append(model.generate(x, max_new_tokens=a.gen, do_sample=False, pad_token_id=0)[0, x.shape[1]:].tolist())
    same = next((i for i, (u, v) in enumerate(zip(*outs)) if u != v), min(map(len, outs)))
    res['gen'].append({'prompt': p, 'tokens_identical_before_first_diff': same, 'total': a.gen})
    print('greedy: %-40r first %d of %d tokens identical' % (p, same, a.gen))
res['seconds'] = time.time() - t0
json.dump(res, open(a.out, 'w'), indent=1); print('wrote', a.out)
