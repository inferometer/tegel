#!/usr/bin/env python3
"""Build a tiny synthetic qwen35 (Qwen3.8-27B dense hybrid) `.basalt` fixture pack.

The pack is intentionally tiny (~2 MiB), deterministic and shaped to pass the engine's qwen35 dense stack and the
old-GPU T5b dense backend without needing any real model weights:

  layers        2: layer 0 Gated DeltaNet (GDN), layer 1 full attention
                full_attention_interval 2, attention.recurrent_layers [true, false]
  widths        n_embd 256, n_ff 256 (whole 256-value blocks)
  attention     n_head 2, n_kv 1, head_dim 256, rope dim 64 (sections [11,11,10,0]), rope base 1e7
  GDN           state 128, k heads 2, v heads 4, conv 4, inner 512
  vocab         261 tokens: 256 GPT-2 byte tokens (id == byte value) + 5 control tokens
  weights       deterministic fixed-seed normal values: Q8_0 projections, BF16 embedding + ssm alpha/beta, F32
                norms/ssm scalars; token embedding BF16. No MTP/drafter (spec 0), no vision.

Why these numbers and not smaller:
  * `dense::Geometry::check()` requires n_embd % 256 == 0, n_ff % 256 == 0, head_dim == 256, rope rot/2 <= 64,
    conv_kernel == 4 (backend compatibility) and eps exactly 1e-6f.
  * `dense::backend_detail::check_backend_compatibility()` rejects `n_vocab < n_embd` (the decode window reuses the
    logits buffer as the FP32 residual); with n_embd=256 the vocabulary therefore needs >= 256 tokens.
  * The upstream GDN kernels do not support n_embd=256, hk=2, hv=4 (`gdn_prompt_supported` /
    `dec_gdn_rec_supported`), so this fixture runs through the old-GPU T5b qwen35 dense extension (`gdn_step` /
    `gdn_chunk`), whose host parity test uses hk=2, hv=4, S=128 and whose geometry check is deferred under old-GPU
    builds. The pack is therefore for old-GPU builds with `INFERRUM_DENSE_BACKEND=auto` (default) or `force`.

The GGUF is written directly in engine forms and converted with `tools/convert/convert.py`'s qwen35 path
(`tools/convert/arch/qwen35.py`); `--verify` then repeats the conversion and checks every byte.

Generated files (default under /mnt/models/inferrum-models/tiny-qwen35/):
  tiny-qwen35.gguf          the source synthetic GGUF
  tiny-qwen35.basalt        the pack
  tiny-qwen35-tokens.txt    prompt token ids (deterministic: bytes of "hello" = 104,101,108,108,111)
  tiny-qwen35-run.sh        helper command (does not run here; GPU run is manual)

Usage:
  python3 tools/convert/make_tiny_qwen35_pack.py [--out PATH] [--seed N] [--force] [--dry-run] [--no-verify]

Run (CPU-only generation):
  /home/shogo/venv-haru/bin/python3 tools/convert/make_tiny_qwen35_pack.py --force

Run on GPU (manual, old-GPU build with T5b dense backend):
  LD_LIBRARY_PATH=/home/shogo/opt/cuda-12.9/lib64 \\
    basalt --model /mnt/models/inferrum-models/tiny-qwen35/tiny-qwen35.basalt \\
           --tokens "104,101,108,108,111" --gpu 0 --max-context 1024 --max-new 8
"""
from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))          # model_file, gguf_reader, gguf_writer, tokenizer

import convert  # noqa: E402
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

DEFAULT_OUT = Path("/mnt/models/inferrum-models/tiny-qwen35/tiny-qwen35.basalt")
DEFAULT_SEED = 20261222

# geometry (see module docstring for the engine constraints that set these)
N_LAYERS = 2
N_EMBD = 256
N_FF = 256
N_HEAD, N_KV, HEAD_DIM = 2, 1, 256
ROPE_DIM = 64
ROPE_SECTIONS = [11, 11, 10, 0]
ROPE_THETA = 10_000_000.0
RMS_EPS = 1e-6
CONTEXT_LENGTH = 1024
GDN_STATE = 128
GDN_K_HEADS = 2
GDN_V_HEADS = 4
GDN_CONV = 4
GDN_INNER = GDN_V_HEADS * GDN_STATE          # ssm.inner_size / value width
FULL_ATTENTION_INTERVAL = 2
AQ = N_HEAD * HEAD_DIM                       # 512
KV = N_KV * HEAD_DIM                         # 256
GDN_C = 2 * GDN_K_HEADS * GDN_STATE + GDN_V_HEADS * GDN_STATE   # 1024
GDN_VD = GDN_V_HEADS * GDN_STATE             # 512

# tokenizer: 256 GPT-2 byte tokens (id == byte) + 5 control tokens (261 >= n_embd for backend compatibility)
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>"]
N_VOCAB = 256 + len(SPECIAL_TOKENS)          # 261
PROMPT_BYTES = b"hello"
PROMPT_IDS = list(PROMPT_BYTES)               # [104, 101, 108, 108, 111]
CHAT_TEMPLATE = ("{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}"
                 "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte -> printable character map (same as tools/tokenizer.py)."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = _bytes_to_unicode()
TOKENS = [BYTE_TO_UNICODE[b] for b in range(256)] + SPECIAL_TOKENS


def _q8(name, g, rng, shape):
    """Write a Q8_0 matrix in GGUF order [cols, rows] (cols a multiple of 32)."""
    cols, rows = int(shape[0]), int(np.prod(shape[1:])) if len(shape) > 1 else 1
    vals = (rng.standard_normal(rows * cols) * (1.0 / np.sqrt(cols))).astype(np.float32)
    if not np.isfinite(vals).all():
        raise RuntimeError(f"{name}: non-finite generated values")
    g.add_raw(name, list(shape), "Q8_0", S.q8_0(vals))


def _bf16(name, g, rng, shape, scale):
    n = int(np.prod(shape))
    vals = (rng.standard_normal(n) * scale).astype(np.float32)
    if not np.isfinite(vals).all():
        raise RuntimeError(f"{name}: non-finite generated values")
    g.add_raw(name, list(shape), "BF16", ggufq.quantize(vals, ggufq.GGMLQuantizationType.BF16).tobytes())


def _f32(name, g, rng, shape, near=None, scale=0.05, raw=None):
    n = int(np.prod(shape))
    if raw is not None:
        vals = np.asarray(raw, dtype=np.float32).reshape(n)
    elif near is not None:
        vals = (float(near) + scale * rng.standard_normal(n)).astype(np.float32)
    else:
        vals = (scale * rng.standard_normal(n)).astype(np.float32)
    if not np.isfinite(vals).all():
        raise RuntimeError(f"{name}: non-finite generated values")
    g.add_raw(name, list(shape), "F32", vals.astype("<f4").tobytes())


def geometry() -> dict:
    """The fixture geometry as a plain dict (for tests and reporting)."""
    return {
        "architecture": "qwen35", "block_count": N_LAYERS, "embedding_length": N_EMBD,
        "feed_forward_length": N_FF, "context_length": CONTEXT_LENGTH,
        "attention.head_count": N_HEAD, "attention.head_count_kv": N_KV,
        "attention.key_length": HEAD_DIM, "attention.value_length": HEAD_DIM,
        "attention.layer_norm_rms_epsilon": RMS_EPS,
        "rope.dimension_count": ROPE_DIM, "rope.dimension_sections": list(ROPE_SECTIONS),
        "rope.freq_base": ROPE_THETA,
        "ssm.state_size": GDN_STATE, "ssm.group_count": GDN_K_HEADS,
        "ssm.time_step_rank": GDN_V_HEADS, "ssm.conv_kernel": GDN_CONV, "ssm.inner_size": GDN_INNER,
        "full_attention_interval": FULL_ATTENTION_INTERVAL, "nextn_predict_layers": 0,
        "vocab_size": N_VOCAB, "recurrent_layers": [True, False],
    }


def build_gguf(path: Path, seed: int = DEFAULT_SEED) -> Path:
    """Write the synthetic GGUF at `path`; deterministic for a given seed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = GGUFWriter()
    g.add("general.architecture", "qwen35", "string")
    g.add("general.type", "model", "string")
    g.add("general.name", "Tiny-Qwen35-Fixture", "string")
    g.add("general.license", "apache-2.0", "string")
    g.add("general.quantized_by", "Inferrum test fixture", "string")
    g.add("general.sampling.temp", 1.0, "f32")
    g.add("general.sampling.top_p", 0.95, "f32")
    g.add("general.sampling.top_k", 20, "u32")
    P = "qwen35."
    g.add(P + "block_count", N_LAYERS, "u32")
    g.add(P + "context_length", CONTEXT_LENGTH, "u32")
    g.add(P + "embedding_length", N_EMBD, "u32")
    g.add(P + "feed_forward_length", N_FF, "u32")
    g.add(P + "attention.head_count", N_HEAD, "u32")
    g.add(P + "attention.head_count_kv", N_KV, "u32")
    g.add(P + "attention.key_length", HEAD_DIM, "u32")
    g.add(P + "attention.value_length", HEAD_DIM, "u32")
    g.add(P + "attention.layer_norm_rms_epsilon", RMS_EPS, "f32")
    g.add(P + "rope.dimension_count", ROPE_DIM, "u32")
    g.add(P + "rope.dimension_sections", list(ROPE_SECTIONS), "array:u32")
    g.add(P + "rope.freq_base", ROPE_THETA, "f32")
    g.add(P + "ssm.conv_kernel", GDN_CONV, "u32")
    g.add(P + "ssm.state_size", GDN_STATE, "u32")
    g.add(P + "ssm.group_count", GDN_K_HEADS, "u32")
    g.add(P + "ssm.time_step_rank", GDN_V_HEADS, "u32")
    g.add(P + "ssm.inner_size", GDN_INNER, "u32")
    g.add(P + "full_attention_interval", FULL_ATTENTION_INTERVAL, "u32")
    g.add(P + "nextn_predict_layers", 0, "u32")
    g.add(P + "attention.recurrent_layers", [True, False], "array:bool")
    # tokenizer
    g.add("tokenizer.ggml.model", "gpt2", "string")
    g.add("tokenizer.ggml.pre", "qwen35", "string")
    g.add("tokenizer.ggml.tokens", list(TOKENS), "array:string")
    g.add("tokenizer.ggml.token_type", [1] * 256 + [3] * len(SPECIAL_TOKENS), "array:i32")
    g.add("tokenizer.ggml.merges", [], "array:string")
    g.add("tokenizer.ggml.bos_token_id", 256, "u32")
    g.add("tokenizer.ggml.eos_token_id", 258, "u32")
    g.add("tokenizer.ggml.padding_token_id", 256, "u32")
    g.add("tokenizer.chat_template", CHAT_TEMPLATE, "string")

    rng = np.random.default_rng(seed)
    # embeddings and head
    _bf16("token_embd.weight", g, rng, [N_EMBD, N_VOCAB], 0.08)
    _f32("output_norm.weight", g, rng, [N_EMBD], near=1.0)
    _q8("output.weight", g, rng, [N_EMBD, N_VOCAB])

    def norm(name):
        _f32(name, g, rng, [N_EMBD], near=1.0)

    def ffn(pfx):
        _q8(pfx + "ffn_gate.weight", g, rng, [N_EMBD, N_FF])
        _q8(pfx + "ffn_up.weight", g, rng, [N_EMBD, N_FF])
        _q8(pfx + "ffn_down.weight", g, rng, [N_FF, N_EMBD])

    # layer 0: GDN
    p = "blk.0."
    norm(p + "attn_norm.weight")
    norm(p + "post_attention_norm.weight")
    _q8(p + "attn_qkv.weight", g, rng, [N_EMBD, GDN_C])
    _q8(p + "attn_gate.weight", g, rng, [N_EMBD, GDN_VD])
    _q8(p + "ssm_out.weight", g, rng, [GDN_VD, N_EMBD])
    _bf16(p + "ssm_alpha.weight", g, rng, [N_EMBD, GDN_V_HEADS], 0.5 / np.sqrt(N_EMBD))
    _bf16(p + "ssm_beta.weight", g, rng, [N_EMBD, GDN_V_HEADS], 0.5 / np.sqrt(N_EMBD))
    _f32(p + "ssm_a", g, rng, [GDN_V_HEADS], raw=-(0.05 + 0.10 * rng.random(GDN_V_HEADS)))
    _f32(p + "ssm_dt.bias", g, rng, [GDN_V_HEADS], scale=0.1)
    _f32(p + "ssm_conv1d.weight", g, rng, [GDN_CONV, GDN_C], scale=0.1)
    _f32(p + "ssm_norm.weight", g, rng, [GDN_STATE], near=1.0)
    ffn(p)

    # layer 1: full attention
    p = "blk.1."
    norm(p + "attn_norm.weight")
    norm(p + "post_attention_norm.weight")
    _q8(p + "attn_q.weight", g, rng, [N_EMBD, 2 * AQ])
    _q8(p + "attn_k.weight", g, rng, [N_EMBD, KV])
    _q8(p + "attn_v.weight", g, rng, [N_EMBD, KV])
    _q8(p + "attn_output.weight", g, rng, [AQ, N_EMBD])
    _f32(p + "attn_q_norm.weight", g, rng, [HEAD_DIM], near=1.0)
    _f32(p + "attn_k_norm.weight", g, rng, [HEAD_DIM], near=1.0)
    ffn(p)

    return g.write(path)


def convert_args(gguf: Path, out: Path, *, name="Tiny-Qwen35-Fixture", force=False, dry_run=False):
    # The attributes convert.convert reads before dispatching qwen35 to arch/qwen35.py.
    return SimpleNamespace(
        gguf=[str(gguf)], mmproj=None, out=str(out), mtp_source=None, mtp_dense=None, draft_vocab=None,
        name=name, compat_bf16=False, no_vision=True, force=force, sections_from=None, dry_run=dry_run,
        workers=2, hf_dir=None, dspark=None, dfly=None, dmtp=None,
    )


def write_tokens_file(path: Path, prompt_ids=None) -> Path:
    ids = list(PROMPT_IDS if prompt_ids is None else prompt_ids)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(str(i) for i in ids) + "\n", encoding="utf-8")
    return path


def write_run_script(path: Path, pack: Path, tokens: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = ",".join(str(i) for i in PROMPT_IDS)
    text = (
        "#!/bin/sh\n"
        "# Tiny qwen35 fixture run command (old-GPU T5b dense backend; CPU-only generation, GPU run is manual).\n"
        "# Override BASALT=/path/to/basalt to choose the binary.\n"
        "set -eu\n"
        f'HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\n'
        'export LD_LIBRARY_PATH="/home/shogo/opt/cuda-12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
        f'exec "${{BASALT:-basalt}}" --model "${{1:-{pack}}}" --tokens "{ids}" \\\n'
        "  --gpu 0 --max-context 1024 --max-new 8\n"
    )
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def make_tiny_pack(out: Path = DEFAULT_OUT, *, gguf: Path | None = None, tokens_file: Path | None = None,
                   run_script: Path | None = None, seed: int = DEFAULT_SEED, force: bool = False,
                   dry_run: bool = False, verify: bool = True, name: str = "Tiny-Qwen35-Fixture") -> Path:
    out = Path(out)
    gguf = Path(gguf) if gguf is not None else out.with_suffix(".gguf")
    if out.exists() and not force and not dry_run:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    build_gguf(gguf, seed=seed)
    convert.convert(convert_args(gguf, out, name=name, force=force, dry_run=dry_run))
    if not dry_run:
        if verify and not verify_pack.verify(str(out), str(gguf), workers=2):
            raise SystemExit(f"verify failed for {out}")
        tokens_file = Path(tokens_file) if tokens_file is not None else out.with_name(out.stem + "-tokens.txt")
        run_script = Path(run_script) if run_script is not None else out.with_name(out.stem + "-run.sh")
        write_tokens_file(tokens_file)
        write_run_script(run_script, out, tokens_file)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"pack path (default {DEFAULT_OUT})")
    ap.add_argument("--gguf", help="source GGUF path (default: the --out stem + .gguf)")
    ap.add_argument("--tokens-file", help="prompt token ids file (default: the --out stem + -tokens.txt)")
    ap.add_argument("--run-script", help="run script path (default: the --out stem + -run.sh)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"weight RNG seed (default {DEFAULT_SEED})")
    ap.add_argument("--force", action="store_true", help="overwrite existing pack")
    ap.add_argument("--dry-run", action="store_true", help="only run the converter's dry run (the GGUF is written)")
    ap.add_argument("--no-verify", action="store_true", help="skip the repeated-conversion --verify pass")
    a = ap.parse_args(argv)
    out = Path(a.out)
    gguf = Path(a.gguf) if a.gguf else out.with_suffix(".gguf")
    if out.exists() and not a.force and not a.dry_run:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    build_gguf(gguf, seed=a.seed)
    convert.convert(convert_args(gguf, out, force=a.force, dry_run=a.dry_run))
    if a.dry_run:
        return 0
    if not a.no_verify and not verify_pack.verify(str(out), str(gguf), workers=2):
        return 1
    tokens = Path(a.tokens_file) if a.tokens_file else out.with_name(out.stem + "-tokens.txt")
    run = Path(a.run_script) if a.run_script else out.with_name(out.stem + "-run.sh")
    write_tokens_file(tokens)
    write_run_script(run, out, tokens)
    size = out.stat().st_size
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"tiny qwen35 pack: {out} ({size} bytes, sha256 {digest[:16]}...)")
    print(f"  source GGUF: {gguf}")
    print(f"  tokens file: {tokens}  ids: {','.join(str(i) for i in PROMPT_IDS)}")
    print(f"  run script:  {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
