"""shared by the moe_model scripts: load the model, find its MoE parts, get real text, change the SM clock.

the model is any Hugging Face MoE causal LM; the default is IBM Granite 3.0 1B-A400M (32 experts, top-8).
OLMoE (allenai/OLMoE-1B-7B-0924) and Mixtral-style models work too: the MoE block is found by class name,
the router by attribute name.
"""

import pathlib
import subprocess
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # for keb

DEFAULT_MODEL = "ibm-granite/granite-3.0-1b-a400m-base"
HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
DATA = HERE / "data"  # router logits and other large files, not in git


def load_model(name, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).cuda().eval()
    return model, tok


def moe_info(model):
    """the MoE blocks (one per layer), each block's router module and its linear layer, E and top-k."""
    cfg = model.config
    E = next(getattr(cfg, a) for a in ("num_local_experts", "num_experts", "n_routed_experts") if hasattr(cfg, a))
    k = next(getattr(cfg, a) for a in ("num_experts_per_tok", "top_k", "moe_topk") if hasattr(cfg, a))
    blocks = [m for m in model.modules()
              if type(m).__name__.endswith(("MoE", "SparseMoeBlock", "MoeBlock", "MoeMoE"))]
    if not blocks:
        raise SystemExit("found no MoE block (module class name ending in MoE / SparseMoeBlock): "
                         "is this an MoE model?")
    routers, linears = [], []
    for b in blocks:
        r = getattr(b, "router", None) or getattr(b, "gate", None)
        if r is None:
            raise SystemExit(f"{type(b).__name__} has no .router or .gate")
        routers.append(r)
        linears.append(router_linear(r))
    return {"E": E, "k": k, "blocks": blocks, "routers": routers, "linears": linears,
            "block_class": type(blocks[0]).__name__, "router_class": type(routers[0]).__name__}


class LinearView(torch.nn.Module):
    """the router's linear layer (hidden -> E logits) when the router holds the weight itself: transformers 5's
    TopKRouter modules do the matmul, top-k and softmax in one forward and return a tuple."""

    def __init__(self, router):
        super().__init__()
        self.router = router

    def forward(self, x):
        return torch.nn.functional.linear(x, self.router.weight, getattr(self.router, "bias", None))


def router_linear(r):
    """a module mapping hidden states [T, d] to router logits [T, E], whatever the transformers version:
    olmoe / mixtral (older): .gate is an nn.Linear. granite (older): .router.layer is one. newer: .router.weight"""
    if isinstance(r, torch.nn.Linear):
        return r
    if isinstance(getattr(r, "layer", None), torch.nn.Linear):
        return r.layer
    if isinstance(getattr(r, "weight", None), torch.Tensor):
        return LinearView(r)
    raise SystemExit(f"can't find the linear layer of router {type(r).__name__}")


def describe(model, info):
    n = sum(p.numel() for p in model.parameters())
    return (f"{model.config._name_or_path}: {n / 1e9:.2f} B parameters, {len(info['blocks'])} MoE layers "
            f"({info['block_class']}, router {info['router_class']}), {info['E']} experts, top-{info['k']}")


def text_tokens(tok, n_tokens, text_file=None):
    """n_tokens of real English text: --text FILE, or the wikitext-2 test set (needs `datasets`)."""
    if text_file:
        text = pathlib.Path(text_file).read_text(encoding="utf-8", errors="ignore")
    else:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n".join(t for t in ds["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    if len(ids) < n_tokens:  # not enough text: repeat it (only for small files)
        ids = ids.repeat(n_tokens // len(ids) + 1)
    return ids[:n_tokens]


def prompts(tok, batch, length, text_file=None, offset=0):
    """[batch, length] token ids, each row a different stretch of real text."""
    ids = text_tokens(tok, offset + batch * length, text_file)[offset:]
    return ids.view(batch, length).cuda()


class Clock:
    """lock / unlock the SM clock with sudo nvidia-smi, timing each change. use inside keb's GpuSettings
    with-block, which puts the clock and power limit back however the run ends."""

    def __init__(self, meter):
        self.bus = meter.pci_bus_id()

    def set(self, mhz):
        """mhz None = default (unlocked). returns how long nvidia-smi took, in seconds."""
        args = ["-rgc"] if mhz is None else ["-lgc", f"{mhz},{mhz}"]
        t0 = time.perf_counter()
        r = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", self.bus, *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"nvidia-smi {' '.join(args)} failed: {(r.stderr or r.stdout).strip()}")
        return time.perf_counter() - t0


def versions():
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__}
