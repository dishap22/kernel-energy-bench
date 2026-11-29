#!/usr/bin/env python3
# Download ONLY what the layer benchmark needs from Llama-2-7B (about 370 MB, not the 13 GB model):
# layer 0 (q, k, v, o, up, down projections and the two norm weights) and 8192 rows of the token
# embedding table. Uses HTTP range requests on the safetensors shards. Plain python3, no packages.
#
#   python3 tools/get_llama_layer.py                 # -> llama_l0/  (then block_bench --weights llama_l0)
#   python3 tools/get_llama_layer.py --out DIR --repo NousResearch/Llama-2-7b-hf
#   python3 tools/get_llama_layer.py --src /path/to/local/Llama-2-7b-hf    # from a local copy instead
#
# If the GPU machine has no internet: run this on your laptop and copy the llama_l0 folder over.
# Set HF_TOKEN=... if you use the gated meta-llama repo. Files are raw tensors as stored ([out][in],
# fp16 or bf16, see meta.txt); block_bench transposes / converts them when it loads them.
import argparse, json, os, struct, sys, time, urllib.request

NAMES = {
    "q.bin": "model.layers.0.self_attn.q_proj.weight",
    "k.bin": "model.layers.0.self_attn.k_proj.weight",
    "v.bin": "model.layers.0.self_attn.v_proj.weight",
    "o.bin": "model.layers.0.self_attn.o_proj.weight",
    "up.bin": "model.layers.0.mlp.up_proj.weight",
    "down.bin": "model.layers.0.mlp.down_proj.weight",
    "ln1.bin": "model.layers.0.input_layernorm.weight",
    "ln2.bin": "model.layers.0.post_attention_layernorm.weight",
    "emb.bin": "model.embed_tokens.weight",
}


class Source:
    def __init__(self, repo, src, rev):
        self.repo, self.src, self.rev = repo, src, rev

    def _url(self, f):
        return "https://huggingface.co/%s/resolve/%s/%s" % (self.repo, self.rev, f)

    def read(self, f, start=None, n=None):
        if self.src:
            with open(os.path.join(self.src, f), "rb") as fh:
                if start is None:
                    return fh.read()
                fh.seek(start)
                return fh.read(n)
        h = {"User-Agent": "layer-bench/1.0"}
        if os.environ.get("HF_TOKEN"):
            h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
        if start is not None:
            h["Range"] = "bytes=%d-%d" % (start, start + n - 1)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(self._url(f), headers=h), timeout=60) as r:
                    if start is not None and r.status != 206:
                        sys.exit("server ignored the range request (status %d); try --src with a local copy" % r.status)
                    out = bytearray()
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        out += b
                    if n is not None and len(out) != n:
                        raise IOError("short read %d of %d" % (len(out), n))
                    return bytes(out)
            except Exception as e:  # network hiccup: retry with backoff
                if attempt == 3:
                    raise
                print("  retry (%s)" % e)
                time.sleep(2 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="llama_l0")
    ap.add_argument("--repo", default="NousResearch/Llama-2-7b-hf")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--src", default="", help="local folder with the safetensors files instead of downloading")
    ap.add_argument("--rows", type=int, default=8192, help="embedding rows to keep (the layer input)")
    ap.add_argument("--first", type=int, default=1000, help="first token id of the embedding rows")
    a = ap.parse_args()
    s = Source(a.repo, a.src, a.rev)
    os.makedirs(a.out, exist_ok=True)

    try:
        idx = json.loads(s.read("model.safetensors.index.json"))["weight_map"]
    except Exception as e:
        sys.exit("cannot read the model index (%s). No internet here? Run this on another machine and copy %s/ over." % (e, a.out))
    headers = {}
    dtype = None
    for fname, tname in NAMES.items():
        shard = idx[tname]
        if shard not in headers:
            n = struct.unpack("<Q", s.read(shard, 0, 8))[0]
            headers[shard] = (8 + n, json.loads(s.read(shard, 8, n)))
        base, hd = headers[shard]
        t = hd[tname]
        if t["dtype"] not in ("F16", "BF16"):
            sys.exit("%s has dtype %s (need F16 or BF16)" % (tname, t["dtype"]))
        if dtype and t["dtype"] != dtype:
            sys.exit("mixed dtypes in the checkpoint")
        dtype = t["dtype"]
        b0, b1 = t["data_offsets"]
        shape = t["shape"]
        if fname == "emb.bin":  # only rows first .. first+rows-1
            row = shape[1] * 2
            b0, b1 = b0 + a.first * row, b0 + (a.first + a.rows) * row
            shape = [a.rows, shape[1]]
        print("%-9s %-50s %-14s %7.1f MB" % (fname, tname, "x".join(map(str, shape)), (b1 - b0) / 1e6), flush=True)
        data = s.read(shard, base + b0, b1 - b0)
        with open(os.path.join(a.out, fname), "wb") as fh:
            fh.write(data)
    with open(os.path.join(a.out, "meta.txt"), "w") as fh:
        fh.write("dtype %s\nrepo %s\nemb_first %d\nemb_rows %d\n" % (dtype, a.src or a.repo, a.first, a.rows))
    print("done -> %s/ (dtype %s). Use: block_bench --weights %s" % (a.out, dtype, a.out))


if __name__ == "__main__":
    main()
