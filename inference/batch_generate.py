"""Batched sampling from a base model (+ optional LoRA adapter), one process per GPU.

Library use (used by eval/code_eval.py and data/scripts/build_data_v1.py):

    from inference.batch_generate import generate_many
    outs = generate_many(items, model="Qwen/Qwen2.5-Coder-1.5B", adapter=None,
                         n=5, temperature=0.8, greedy=True)

`items` is a list of {"key": str, "text": str} where text is the full model
input (already rendered with the prompt template, or a chat-formatted string
when chat=True). Returns {key: {"greedy": str|None, "samples": [str, ...]}}.

With several visible GPUs the items are sharded across them: each shard runs
in its own subprocess pinned with CUDA_VISIBLE_DEVICES.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from inference.prompt import STOP_STRINGS, cut_at_stop


def _load(model_name, adapter, dtype, load_in_4bit=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt, quantization_config=q,
                                                     device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if not load_in_4bit:
            model = model.merge_and_unload()
    model.eval()
    return model, tok, device


def _run_batches(model, tok, device, texts, *, sample, n, temperature, top_p,
                 max_new_tokens, batch_seqs):
    import torch

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    per = n if sample else 1
    bs = max(1, batch_seqs // per)
    out = [None] * len(texts)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        kw = dict(  # noqa: C408
            max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                  eos_token_id=tok.eos_token_id, stop_strings=STOP_STRINGS, tokenizer=tok)
        if sample:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p,
                      num_return_sequences=n)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            gen = model.generate(**enc, **kw)
        gen = gen[:, enc["input_ids"].shape[1]:]
        dec = [cut_at_stop(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]
        for j, i in enumerate(idx):
            out[i] = dec[j * per:(j + 1) * per]
        print(f"[gen] {min(b + bs, len(order))}/{len(order)} prompts", flush=True)
    return out


def _worker(spec_path, out_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    import torch
    torch.manual_seed(spec.get("seed", 0))
    model, tok, device = _load(spec["model"], spec.get("adapter"), spec.get("dtype", "fp16"),
                               spec.get("load_in_4bit", False))
    items = spec["items"]
    texts = [it["text"] for it in items]
    res = {it["key"]: {"greedy": None, "samples": []} for it in items}
    if spec["greedy"]:
        g = _run_batches(model, tok, device, texts, sample=False, n=1, temperature=0,
                         top_p=1.0, max_new_tokens=spec["max_new_tokens"],
                         batch_seqs=spec["batch_seqs"])
        for it, o in zip(items, g):
            res[it["key"]]["greedy"] = o[0]
    if spec["n"] > 0:
        s = _run_batches(model, tok, device, texts, sample=True, n=spec["n"],
                         temperature=spec["temperature"], top_p=spec["top_p"],
                         max_new_tokens=spec["max_new_tokens"], batch_seqs=spec["batch_seqs"])
        for it, o in zip(items, s):
            res[it["key"]]["samples"] = o
    Path(out_path).write_text(json.dumps(res), encoding="utf-8")


def n_gpus():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def generate_many(items, *, model, adapter=None, n=5, temperature=0.8, top_p=0.95,
                  greedy=True, max_new_tokens=512, batch_seqs=48, dtype=None, seed=0,
                  load_in_4bit=False):
    gpus = n_gpus()
    dtype = dtype or ("fp16" if gpus else "fp32")
    shards = max(1, gpus)
    tmp = tempfile.mkdtemp(prefix="gen_")
    procs, outs = [], []
    for s in range(shards):
        spec = dict(  # noqa: C408
            model=model, adapter=adapter, n=n, temperature=temperature, top_p=top_p,
                    greedy=greedy, max_new_tokens=max_new_tokens, batch_seqs=batch_seqs,
                    dtype=dtype, seed=seed + s, items=items[s::shards],
                    load_in_4bit=load_in_4bit)
        sp, op = os.path.join(tmp, f"spec{s}.json"), os.path.join(tmp, f"out{s}.json")
        Path(sp).write_text(json.dumps(spec), encoding="utf-8")
        env = dict(os.environ)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(s)
        procs.append(subprocess.Popen([sys.executable, "-m", "inference.batch_generate",
                                       sp, op], env=env))
        outs.append(op)
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"generation worker failed: exit codes {codes}")
    res = {}
    for op in outs:
        res.update(json.loads(Path(op).read_text(encoding="utf-8")))
    return res


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2])
