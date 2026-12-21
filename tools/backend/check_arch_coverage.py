#!/usr/bin/env python3
"""Check that a CUDA binary/archive contains SASS cubins for every expected old-GPU target arch.

Fork-owned verification tool for Inferrum (Pascal through Ampere). Uses cuobjdump to list the
fatbin contents and fails if an expected arch is missing, an unexpected old-GPU-forbidden arch is
present, or a requested PTX check fails.

Examples:
  # Legacy artifact (CUDA 12.9 profile): all of sm_60,61,70,72,75,80,86 must be present
  tools/backend/check_arch_coverage.py --profile legacy --cuobjdump /home/shogo/opt/cuda-12.9/bin/cuobjdump bin/basalt

  # Modern artifact (CUDA 13 profile): sm_75,80,86; no Pascal/Volta/Ada/Blackwell
  tools/backend/check_arch_coverage.py --profile modern --cuobjdump /home/shogo/opt/cuda-13.0/bin/cuobjdump bin/basalt

  # Explicit list / union across several archives
  tools/backend/check_arch_coverage.py --arches 75,80,86 --union build/generated/foo.o build/bar.a
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

PROFILES = {
    "legacy": ["60", "61", "70", "72", "75", "80", "86"],
    "modern": ["75", "80", "86"],
}

# Arch ids that must never leak into an old-GPU artifact by default. The fork targets Pascal
# through Ampere only: Ada sm_89 and Blackwell sm_90/100/103/110/120/121 are donor references.
DEFAULT_FORBIDDEN = ["89", "90", "100", "101", "103", "110", "120", "121"]

ELF_RE = re.compile(r"ELF file\s+\d+:\s+\S*?(?:\.|^|/)sm_(\d+[a-z]?)\.cubin")
PTX_RE = re.compile(r"PTX file\s+\d+:\s+\S*?(?:\.|^|/)(?:sm|compute)_(\d+[a-z]?)\.ptx")


def sort_key(arch: str):
    m = re.match(r"(\d+)([a-z]?)", arch)
    return (int(m.group(1)), m.group(2)) if m else (0, arch)


@dataclass
class FileReport:
    path: str
    elf: set[str] = field(default_factory=set)
    ptx: set[str] = field(default_factory=set)
    raw_elf: list[str] = field(default_factory=list)
    raw_ptx: list[str] = field(default_factory=list)
    error: str | None = None


def find_cuobjdump(explicit: str | None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("CUOBJDUMP"):
        candidates.append(os.environ["CUOBJDUMP"])
    for env in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"):
        root = os.environ.get(env)
        if root:
            candidates.append(os.path.join(root, "bin", "cuobjdump"))
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(os.path.join(os.path.dirname(os.path.realpath(nvcc)), "cuobjdump"))
    found = shutil.which("cuobjdump")
    if found:
        candidates.append(found)
    for c in candidates:
        if c and (os.path.isfile(c) or shutil.which(c)):
            return c
    sys.stderr.write(
        "check_arch_coverage: cuobjdump not found; pass --cuobjdump /path/to/cuobjdump "
        "(e.g. /home/shogo/opt/cuda-12.9/bin/cuobjdump) or put the CUDA toolkit bin on PATH\n"
    )
    raise SystemExit(2)


def run_cuobjdump(tool: str, mode: str, path: str) -> tuple[int, str]:
    proc = subprocess.run(
        [tool, mode, path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    return proc.returncode, proc.stdout


def inspect_file(tool: str, path: str, want_ptx: bool) -> FileReport:
    rep = FileReport(path=path)
    rc, out = run_cuobjdump(tool, "--list-elf", path)
    rep.raw_elf = out.splitlines()
    for line in rep.raw_elf:
        m = ELF_RE.search(line)
        if m:
            rep.elf.add(m.group(1))
    if rc != 0 and not rep.elf:
        # cuobjdump returns nonzero for files without a CUDA fatbin (e.g. host-only objects).
        rep.error = f"cuobjdump --list-elf failed (rc={rc}): {out.strip()[:400]}"
        return rep
    if want_ptx:
        rc2, out2 = run_cuobjdump(tool, "--list-ptx", path)
        rep.raw_ptx = out2.splitlines()
        for line in rep.raw_ptx:
            m = PTX_RE.search(line)
            if m:
                rep.ptx.add(m.group(1))
        if rc2 != 0 and not rep.ptx and not rep.error:
            # Not fatal: a real-only build has no PTX at all.
            pass
    return rep


def parse_arch_list(value: str) -> list[str]:
    return [a.strip() for a in value.replace(";", ",").split(",") if a.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="CUDA binaries, fatbins, object files or static archives")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="expected release profile arch set")
    parser.add_argument("--arches", help="explicit comma/semicolon list of expected arch numbers (e.g. 60,61,75,86)")
    parser.add_argument("--forbid", help="comma/semicolon list of forbidden arch numbers; default: %s" % ",".join(DEFAULT_FORBIDDEN))
    parser.add_argument("--allow-forbidden", action="store_true", help="do not fail on Ada/Blackwell/other extra archs")
    parser.add_argument("--union", action="store_true", help="expected archs must appear in the union of all files (default: in every file)")
    parser.add_argument("--require-ptx", action="store_true", help="also require virtual PTX (compute_XX) for each expected arch")
    parser.add_argument("--cuobjdump", help="path to cuobjdump (default: CUOBJDUMP env, toolkit nvcc sibling, PATH)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.profile and args.arches:
        parser.error("use --profile or --arches, not both")
    if args.profile:
        expected = PROFILES[args.profile]
    elif args.arches:
        expected = parse_arch_list(args.arches)
    else:
        parser.error("one of --profile or --arches is required")
    expected = sorted(set(expected), key=sort_key)

    forbidden = [] if args.allow_forbidden else parse_arch_list(args.forbid) if args.forbid is not None else DEFAULT_FORBIDDEN
    tool = find_cuobjdump(args.cuobjdump)

    reports = [inspect_file(tool, path, args.require_ptx) for path in args.files]
    failures: list[str] = []
    for rep in reports:
        if rep.error:
            failures.append(f"{rep.path}: {rep.error}")

    def missing_from(elf: set[str], ptx: set[str]) -> list[str]:
        miss = [a for a in expected if a not in elf]
        if args.require_ptx:
            miss += [f"compute_{a}" for a in expected if a not in ptx]
        return miss

    def present_forbidden(elf: set[str]) -> list[str]:
        return sorted([a for a in elf if a in forbidden], key=sort_key)

    if args.union:
        all_elf = set().union(*(r.elf for r in reports)) if reports else set()
        all_ptx = set().union(*(r.ptx for r in reports)) if reports else set()
        miss = missing_from(all_elf, all_ptx)
        if miss:
            failures.append("missing archs in union: " + ", ".join(miss))
        extra = present_forbidden(all_elf)
        if extra:
            failures.append("forbidden archs present in union: " + ", ".join("sm_" + a for a in extra))
    else:
        for rep in reports:
            if rep.error:
                continue
            miss = missing_from(rep.elf, rep.ptx)
            if miss:
                failures.append(f"{rep.path}: missing archs: " + ", ".join(miss))
            extra = present_forbidden(rep.elf)
            if extra:
                failures.append(f"{rep.path}: forbidden archs present: " + ", ".join("sm_" + a for a in extra))

    result = {
        "ok": not failures,
        "profile": args.profile,
        "expected": expected,
        "forbidden": forbidden,
        "files": [
            {
                "path": r.path,
                "elf": sorted(r.elf, key=sort_key),
                "ptx": sorted(r.ptx, key=sort_key),
                "error": r.error,
            }
            for r in reports
        ],
        "failures": failures,
    }

    if args.json:
        print(json.dumps(result, indent=2))
    elif not args.quiet:
        for r in reports:
            elf = ",".join("sm_" + a for a in sorted(r.elf, key=sort_key)) or "(none)"
            ptx = ",".join("compute_" + a for a in sorted(r.ptx, key=sort_key)) or "(none)"
            print(f"file: {r.path}\n  ELF: {elf}\n  PTX: {ptx}")
            if r.error:
                print(f"  error: {r.error}")
        label = args.profile if args.profile else "custom"
        if failures:
            print(f"FAIL ({label}): expected " + ",".join("sm_" + a for a in expected))
            for f in failures:
                print("  - " + f)
        else:
            print(f"OK ({label}): expected " + ",".join("sm_" + a for a in expected) + " present")

    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
