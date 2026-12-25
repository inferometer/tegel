#!/usr/bin/env python3
"""Greedy token + logits parity check: old-GPU basalt packs vs independent llama.cpp.

What it does
  For each fixed case, runs two deterministic processes on the *same explicit token ids*:
    1. llama.cpp reference helper (ref_llama_tokens.cpp, pure CPU: --ngl 0, op_offload=0)
       --tokens <ids> --max-new N --ctx 1024 --threads 6 --logits-file ...
    2. basalt --model <pack.basalt> --tokens <ids> --max-new N --max-context 1024 ...
  Both sides use argmax/greedy (temperature 0; basalt defaults to greedy).  It parses the
  generated token ids from each log and (when basalt writes --diag-logits, Qwen3.8 and
  Nemotron do; the old-GPU Qwen4 runtime currently does not) compares f32 logit rows up to
  and including the first diverging token's logits row.  Rows after a token divergence
  are different histories and are not compared.

The reference helper must be built against a llama.cpp tree/library; pass --build-ref (or
build it once by hand) with --llama-src/--llama-lib.  This script never starts a server;
each process is sequential and bounded by --timeout.  It writes only the requested logs and
logit dumps to --out-dir (default: tegel-parity under the temporary folder).

Example:
  python3 tools/oldgpu/accuracy_parity/run.py --models models --llama-src ../llama.cpp --build-ref \\
    --cases qwen38_real16,nemotron_real16   # without --cases: all cases (~2 min, Qwen4 is slow)

Reference version used for the 2026-12-22 evidence: llama.cpp build 1.2.0-dev, commit
14e7c7adc73efa66de842a1f89802fa03d6c34a6.
"""
import argparse
import array
import heapq
import json
import math
import os
import re
import subprocess
import sys
import tempfile

# The files of a case, in the folder of --models.
MODELS = {
    "qwen4": {
        "basalt": "Qwen4-35B-A3B-UD-IQ4_XS.basalt",
        "gguf": "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    },
    "qwen38": {
        "basalt": "Qwen3.8-27B-UD-Q3_K_XL.preserve.basalt",
        "gguf": "Qwen3.8-27B-UD-Q3_K_XL.gguf",
    },
    "nemotron": {
        "basalt": "cascade-3-Q4_0-experts-Q8_0.basalt",
        "gguf": "cascade-3-Q4_0-experts-Q8_0.gguf",
    },
}

# Prompt ids are explicit so neither engine's tokenizer/BOS handling is involved.
# Qwen4/Qwen3.8 tokenize "The capital of France is" to 760,6511,314,9338,369.
# Nemotron appends BOS 1 and tokenizes it to 1784,8961,1307,5498,1395.
QWEN_REAL = [760, 6511, 314, 9338, 369]
NEMO_REAL = [1, 1784, 8961, 1307, 5498, 1395]
NEMO_CTX14 = NEMO_REAL + [6993, 2613, 1096, 4848, 1058, 1032, 1049, 1010]

CASES = {
    # name: model, tokens, max_new, basalt args, basalt_diag_logits
    "qwen38_tokens12": ("qwen38", [1, 2], 4,
                        ["--gpu", "0,1", "--gpu-mode", "split", "--spec", "0"], True),
    "qwen38_real16": ("qwen38", QWEN_REAL, 16,
                      ["--gpu", "0,1", "--gpu-mode", "split", "--spec", "0"], True),
    "nemotron_tokens12": ("nemotron", [1, 2], 16, ["--gpu", "0"], True),
    "nemotron_real16": ("nemotron", NEMO_REAL, 16, ["--gpu", "0"], True),
    "nemotron_real16_gpu1": ("nemotron", NEMO_REAL, 16, ["--gpu", "1"], True),
    "nemotron_ctx14_gpu0": ("nemotron", NEMO_CTX14, 1, ["--gpu", "0"], False),
    "nemotron_ctx14_gpu1": ("nemotron", NEMO_CTX14, 1, ["--gpu", "1"], False),
    "qwen4_tokens12": ("qwen4", [1, 2], 8, ["--gpu", "0"], True),
    "qwen4_real8": ("qwen4", QWEN_REAL, 8, ["--gpu", "0"], True),
    "qwen4_real8_int8": ("qwen4", QWEN_REAL, 8, ["--gpu", "0", "--kv", "int8"], True),
    "qwen4_real8_gpu1": ("qwen4", QWEN_REAL, 8, ["--gpu", "1"], True),
}


def build_ref(args):
    ref_bin = os.path.join(args.out_dir, "ref_llama_tokens")
    cpp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_llama_tokens.cpp")
    inc1 = os.path.join(args.llama_src, "include")
    inc2 = os.path.join(args.llama_src, "ggml", "include")
    cmd = ["g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations",
           f"-I{inc1}", f"-I{inc2}", cpp, f"-L{args.llama_lib}",
           f"-Wl,-rpath,{args.llama_lib}", "-lllama", "-o", ref_bin]
    if not os.path.exists(os.path.join(inc1, "llama.h")):
        sys.exit(f"llama.h not found under {inc1}; pass --llama-src/--llama-lib")
    subprocess.run(cmd, check=True)
    return ref_bin


def parse_tokens_log(path, basalt=False):
    text = open(path, "r", errors="replace").read()
    if not basalt:
        m = re.search(r"^REF_GENERATED\s*(.*)$", text, re.M)
        return [int(x) for x in m.group(1).split()] if m else None
    toks = [int(m.group(1)) for m in re.finditer(r"^T\s+(-?\d+)\s*$", text, re.M)]
    if toks:
        return toks
    # old-GPU Qwen4 runtime prints "output  : 16 15 ..."
    m = re.search(r"^output\s*:\s*(.*)$", text, re.M)
    return [int(x) for x in m.group(1).split()] if m else None


def load_logits(path, ref=False):
    raw = open(path, "rb").read()
    if ref:
        if raw[:4] != b"GOLF":
            raise ValueError("reference logits missing GOLF header")
        n_vocab = int.from_bytes(raw[4:8], "little")
        body = raw[16:]
    else:
        n_vocab = None
        body = raw
    if n_vocab is None:
        a = array.array("f")
        a.frombytes(body[: len(body) // 4 * 4])
        return None, a
    a = array.array("f")
    a.frombytes(body[: len(body) // 4 * 4])
    return n_vocab, a


def top_k(a, n_vocab, k=5):
    return heapq.nlargest(k, range(n_vocab), key=lambda i: a[i])


def compare_logits(ref_path, bas_path, n_divergence, all_match):
    n_vocab, ref = load_logits(ref_path, ref=True)
    bas_nv, bas = load_logits(bas_path, ref=False)
    if bas_nv is None:
        bas_nv = n_vocab
    if bas_nv != n_vocab:
        return {"error": f"vocab mismatch ref={n_vocab} basalt={bas_nv}"}
    ref_rows = len(ref) // n_vocab
    bas_rows = len(bas) // n_vocab
    if all_match:
        rows = min(ref_rows, bas_rows)
    elif n_divergence is None:
        rows = 0
    else:
        rows = min(ref_rows, bas_rows, n_divergence + 1)
    per_row = []
    for r in range(rows):
        x = ref[r * n_vocab:(r + 1) * n_vocab]
        y = bas[r * n_vocab:(r + 1) * n_vocab]
        tx = top_k(x, n_vocab)
        ty = top_k(y, n_vocab)
        s2 = nx = ny = dot = maxabs = 0.0
        for u, v in zip(x, y):
            d = v - u
            if abs(d) > maxabs:
                maxabs = abs(d)
            s2 += d * d
            nx += u * u
            ny += v * v
            dot += u * v
        row = {
            "row": r,
            "ref_top1": tx[0], "ref_top1_logit": round(x[tx[0]], 4),
            "bas_top1": ty[0], "bas_top1_logit": round(y[ty[0]], 4),
            "top1_match": tx[0] == ty[0],
            "ref_margin": round(x[tx[0]] - x[tx[1]], 4),
            "max_abs": round(maxabs, 4),
            "rms": round(math.sqrt(s2 / n_vocab), 4),
            "cos": round(dot / math.sqrt(nx * ny), 6),
        }
        if not row["top1_match"]:
            row["ref_top5"] = [(i, round(x[i], 4)) for i in tx]
            row["bas_top5"] = [(i, round(y[i], 4)) for i in ty]
            row["bas_pick_ref_rank"] = 1 + sum(1 for v in x if v > x[ty[0]])
            row["bas_pick_ref_logit"] = round(x[ty[0]], 4)
        per_row.append(row)
    return {"rows_compared": rows, "rows_available": [ref_rows, bas_rows], "rows": per_row}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--models", default="models", help="folder with the packs and GGUFs of the cases")
    ap.add_argument("--basalt", default=os.path.join(root, "bin", "basalt"))
    ap.add_argument("--out-dir", default=os.path.join(tempfile.gettempdir(), "tegel-parity"))
    ap.add_argument("--llama-src", default="../llama.cpp", help="llama.cpp source tree")
    ap.add_argument("--llama-lib", default="", help="folder with libllama.so (default: build/bin of --llama-src)")
    ap.add_argument("--build-ref", action="store_true")
    ap.add_argument("--timeout", type=int, default=240, help="seconds per engine process")
    ap.add_argument("--cases", default="", help="comma-separated subset; default all")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    args.llama_lib = os.path.abspath(args.llama_lib or os.path.join(args.llama_src, "build", "bin"))
    os.makedirs(args.out_dir, exist_ok=True)
    ref_bin = build_ref(args) if args.build_ref else os.path.join(args.out_dir, "ref_llama_tokens")
    if not os.path.exists(ref_bin):
        sys.exit(f"reference helper {ref_bin} missing; run with --build-ref")
    names = [c.strip() for c in args.cases.split(",") if c.strip()] or list(CASES)
    summary = []
    for name in names:
        model, tokens, max_new, bargs, diag = CASES[name]
        paths = {k: os.path.join(args.models, v) for k, v in MODELS[model].items()}
        tok = ",".join(str(t) for t in tokens)
        ref_log = os.path.join(args.out_dir, f"{name}.ref.log")
        bas_log = os.path.join(args.out_dir, f"{name}.basalt.log")
        ref_lg = os.path.join(args.out_dir, f"{name}.ref.logits")
        bas_lg = os.path.join(args.out_dir, f"{name}.basalt.logits")
        for p in (ref_lg, bas_lg):
            if os.path.exists(p):
                os.remove(p)
        ref_cmd = [ref_bin, "--model", paths["gguf"], "--tokens", tok, "--max-new", str(max_new),
                   "--ctx", "1024", "--threads", str(args.threads), "--ngl", "0",
                   "--logits-file", ref_lg]
        bas_cmd = [args.basalt, "--model", paths["basalt"], "--tokens", tok,
                   "--max-new", str(max_new), "--max-context", "1024"] + bargs
        if diag:
            bas_cmd += ["--diag-logits", bas_lg]
        print(f"== {name}: tokens={tok} max_new={max_new}", flush=True)
        try:
            with open(ref_log, "w") as f:
                subprocess.run(ref_cmd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
            with open(bas_log, "w") as f:
                subprocess.run(bas_cmd, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=args.timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"  RUN FAILED: {e}")
            summary.append({"case": name, "error": str(e)})
            continue
        ref_toks = parse_tokens_log(ref_log, basalt=False)
        bas_toks = parse_tokens_log(bas_log, basalt=True)
        if ref_toks is None or bas_toks is None:
            print(f"  PARSE ERROR ref={ref_toks} basalt={bas_toks}")
            summary.append({"case": name, "ref_tokens": ref_toks, "basalt_tokens": bas_toks,
                            "error": "cannot parse tokens"})
            continue
        div = None
        for i, (a, b) in enumerate(zip(ref_toks, bas_toks)):
            if a != b:
                div = i
                break
        if div is None:
            div = None if len(ref_toks) == len(bas_toks) else min(len(ref_toks), len(bas_toks))
        prefix = div if div is not None else min(len(ref_toks), len(bas_toks))
        rec = {"case": name, "prompt_tokens": tokens, "max_new": max_new,
               "ref_tokens": ref_toks, "basalt_tokens": bas_toks,
               "prefix_len": prefix, "first_divergence": div,
               "all_match": div is None}
        if div is not None and div < len(ref_toks) and div < len(bas_toks):
            rec["divergence"] = {"index": div, "ref": ref_toks[div], "basalt": bas_toks[div]}
        print(f"  ref   : {' '.join(map(str, ref_toks))}")
        print(f"  basalt: {' '.join(map(str, bas_toks))}")
        print(f"  -> {'EXACT MATCH' if div is None else f'prefix {prefix}, first divergence index {div}: basalt {bas_toks[div]} vs ref {ref_toks[div]}'}")
        if os.path.exists(ref_lg) and os.path.exists(bas_lg) and os.path.getsize(bas_lg) > 0:
            rec["logits"] = compare_logits(ref_lg, bas_lg, div, div is None)
            lg = rec["logits"]
            if "error" in lg:
                print(f"  logits: {lg['error']}")
            else:
                print(f"  logits rows compared: {lg['rows_compared']}")
                for r in lg["rows"]:
                    line = (f"    row {r['row']}: match={r['top1_match']} ref={r['ref_top1']}({r['ref_top1_logit']}) "
                            f"bas={r['bas_top1']}({r['bas_top1_logit']}) margin_ref={r['ref_margin']} "
                            f"max_abs={r['max_abs']} rms={r['rms']} cos={r['cos']}")
                    print(line)
                    if not r["top1_match"]:
                        print(f"      ref_top5={r['ref_top5']} bas_top5={r['bas_top5']} "
                              f"bas_pick_ref_rank={r['bas_pick_ref_rank']} bas_pick_ref_logit={r['bas_pick_ref_logit']}")
        elif diag:
            print("  logits: basalt did not write a logits file")
        summary.append(rec)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"wrote {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
