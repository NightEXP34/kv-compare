"""Teacher-forced PPL through the engine's native score mode (no reference needed).

The engine runs as `--serve` with `--ppl-out`; a request line

    GEN 1 score={N} score_top={K} ppl_t={T} {comma-separated ids}

teacher-forces the token stream from position N on. With K >= 1 each scored row is one text
line in --ppl-out: `pos target lp_target lse id:lp ...` (K likeliest pairs, most likely first).
PPL of a window = exp(mean(-lp_target)) over its rows. The same rows across KV formats give
paired NLL differences and top-1 agreement.

Engine args: --spec 0, --adapt-swaps 0 --peer-adapt-swaps 0 (fixed expert placement),
--prompt-cache 0 (every request starts from nothing), --max-context >= window size,
--kv FORMAT.

CLI:
  python3 harness/ppl.py run    --kv int8 --size 131072 [--windows 4] [--score-top 16] [--t 16]
  python3 harness/ppl.py report [--kv int8 --size 131072]      # PPL per window from rows tsv
  python3 harness/ppl.py diff   --kv-a fp16 --kv-b int8 --size 131072   # paired comparison
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = Path(os.environ.get("BASALT_ENGINE_DIR", "Basalt-Ada"))
PACK = ENGINE_DIR / "models" / "qwen4-35b-a3b-iq4_xs.basalt"
WINDOWS = ROOT / "corpus" / "windows"
RESULTS = ROOT / "results"


def rows_path(kv: str, size: int) -> Path:
    return RESULTS / "raw" / f"ppl_rows_{kv}_{size}.tsv"


def find_windows(wdir: Path) -> list[Path]:
    """Locate window id files, preferring .npy, falling back to older naming schemes."""
    for pattern in ("window_*.npy", "window_*.ids.npy", "window_*.ids"):
        found = sorted(wdir.glob(pattern))
        if found:
            return found
    return []


def run(kv: str, size: int, score_top: int, t: int, pack: Path = PACK,
        max_windows: int | None = None, append: bool = False,
        score_tail: int = 1024, spec: int = 8,
        tag: str | None = None, exps: list[str] | None = None,
        expert_cache: int | None = None, engine_dir: Path | None = None):
    """Launch one engine process per KV format; score every window of `size`; append rows.

    `tag` (optional) overrides `kv` in output filenames so simulated runs
    (e.g. --kv fp16 --exp kv_sim=2 --tag sim_nvfp4) do not overwrite real results.
    `exps` is a list of KEY=VAL strings forwarded to the engine as --exp KEY=VAL.
    `expert_cache` pins the GPU expert cache slot count via --expert-cache N.
    """
    engine_dir = engine_dir or ENGINE_DIR
    label = tag or kv
    wdir = WINDOWS / str(size)
    windows = find_windows(wdir)
    if not windows:
        sys.exit(f"no windows under {wdir}; run harness/corpus.py build first")
    if max_windows is not None:
        windows = windows[:max_windows]
    out = rows_path(label, size)
    out.parent.mkdir(parents=True, exist_ok=True)
    if append:
        out.touch(exist_ok=True)
    else:
        out.write_text("")
    log = RESULTS / "raw" / f"ppl_engine_{label}_{size}.log"

    args = [str(engine_dir / "bin" / "basalt"), "--serve", "--model", str(pack),
            "--kv", kv, "--spec", str(spec),
            "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
            "--prompt-cache", "0",
            # headroom: the request adds one committed token
            "--max-context", str(size + 4096),
            "--ppl-out", str(out)]
    for item in exps or []:
        args += ["--exp", item]
    if expert_cache is not None:
        args += ["--expert-cache", str(expert_cache)]
    print(f"launching engine: kv={kv} max-context={size} spec={spec} tail={score_tail} -> {out.name}", flush=True)
    t0 = time.time()
    import numpy as np
    with open(log, "w") as lg, subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=lg, text=True, bufsize=1, cwd=engine_dir) as eng:
        for line in eng.stdout:
            if line.startswith("READY"):
                break
        else:
            sys.exit(f"engine exited before READY; see {log}")
        print(f"engine ready in {time.time()-t0:.0f}s; scoring {len(windows)} windows", flush=True)
        for w in windows:
            ids = [str(int(x)) for x in np.load(w)]
            score_start = max(0, len(ids) - score_tail) if score_tail > 0 else 0
            before = out.stat().st_size
            eng.stdin.write(f"GEN 1 score={score_start} score_top={score_top} ppl_t={t} "
                            + ",".join(ids) + "\n")
            eng.stdin.flush()
            status = None
            for line in eng.stdout:
                if line.startswith("ERR"):
                    sys.exit(f"{w.name}: {line.strip()} (see {log})")
                if line.startswith("DONE"):
                    status = line.split()
                    break
            grew = out.stat().st_size - before
            prompt_ms = status[3] if status and len(status) > 3 else "?"
            print(f"  {w.name}: {'DONE' if status else 'NO STATUS'} "
                  f"({grew/1e6:.1f} MB rows, prompt_ms={prompt_ms})", flush=True)
            if status is None:
                sys.exit(f"{w.name}: engine gave no DONE line; see {log}")
        try:
            eng.stdin.write("QUIT\n")
            eng.stdin.flush()
        except Exception:
            pass
    print(f"done: {out}", flush=True)


def parse_rows(path: Path):
    """Text rows (score_top>=1): pos target lp_target lse id:lp ... -> list of dicts."""
    rows = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        try:
            rows.append({"pos": int(f[0]), "target": int(f[1]),
                         "lp_target": float(f[2]), "lse": float(f[3]),
                         "top1": int(f[4].split(":")[0]) if len(f) > 4 and ":" in f[4] else None})
        except ValueError:
            continue
    return rows


def window_ppl(rows: list[dict]) -> float:
    if not rows:
        return float("nan")
    nll = sum(-r["lp_target"] for r in rows) / len(rows)
    return math.exp(nll)


def report(kv: str, size: int):
    out = rows_path(kv, size)
    rows = parse_rows(out)
    # rows are appended per request in window order; a new window restarts at pos 0,
    # so split whenever pos stops increasing
    windows, cur, last = [], [], None
    for r in rows:
        if last is not None and r["pos"] <= last:
            windows.append(cur)
            cur = []
        cur.append(r)
        last = r["pos"]
    if cur:
        windows.append(cur)
    summary = {"kv": kv, "size": size, "rows": len(rows), "windows": len(windows),
               "ppl_per_window": [window_ppl(w) for w in windows]}
    vals = [p for p in summary["ppl_per_window"] if p == p]
    summary["ppl_mean"] = sum(vals) / len(vals) if vals else float("nan")
    dest = RESULTS / "ppl" / f"ppl_{kv}_{size}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def diff(kv_a: str, kv_b: str, size: int):
    ra, rb = parse_rows(rows_path(kv_a, size)), parse_rows(rows_path(kv_b, size))
    if len(ra) != len(rb):
        sys.exit(f"row count differs: {kv_a}={len(ra)} {kv_b}={len(rb)} (same windows required)")
    n = len(ra)
    # lp_target is a log-probability (negative): NLL = -lp_target, so
    # NLL_b - NLL_a = a["lp_target"] - b["lp_target"]  (>0 when b is worse)
    d_nll = sum(a["lp_target"] - b["lp_target"] for a, b in zip(ra, rb)) / n
    top1 = sum(1 for a, b in zip(ra, rb) if a["top1"] == b["top1"]) / n
    ppl_a = math.exp(sum(-r["lp_target"] for r in ra) / n)
    ppl_b = math.exp(sum(-r["lp_target"] for r in rb) / n)
    out = {"size": size, "kv_a": kv_a, "kv_b": kv_b, "rows": n,
           "mean_dNLL(b-a)": d_nll, "ppl_ratio": math.exp(d_nll),
           "ppl_a": ppl_a, "ppl_b": ppl_b, "top1_agreement": top1}
    dest = RESULTS / "ppl" / f"ppl_diff_{kv_a}_vs_{kv_b}_{size}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--kv", required=True)
    r.add_argument("--size", type=int, required=True)
    r.add_argument("--score-top", type=int, default=16)
    r.add_argument("--t", type=int, default=8)
    r.add_argument("--score-tail", type=int, default=1024,
                   help="score last N tokens after fast prefill (0 = score from pos 0)")
    r.add_argument("--spec", type=int, default=8)
    r.add_argument("--pack")
    r.add_argument("--windows", type=int, default=None)
    r.add_argument("--append", action="store_true")
    r.add_argument("--tag", default=None,
                   help="label for output files (defaults to --kv); keeps simulated runs "
                        "from overwriting real results")
    r.add_argument("--exp", action="append", default=None, metavar="KEY=VAL",
                   help="engine experiment flag (repeatable), forwarded as --exp KEY=VAL")
    r.add_argument("--expert-cache", type=int, default=None, metavar="N",
                   help="pin GPU expert cache slots via --expert-cache N")
    r.add_argument("--engine-dir", default=None,
                   help="engine install directory (defaults to $BASALT_ENGINE_DIR or Basalt-Ada)")
    rep = sub.add_parser("report")
    rep.add_argument("--kv", required=True)
    rep.add_argument("--size", type=int, required=True)
    d = sub.add_parser("diff")
    d.add_argument("--kv-a", required=True)
    d.add_argument("--kv-b", required=True)
    d.add_argument("--size", type=int, required=True)
    return ap


def main():
    a = build_parser().parse_args()
    if a.cmd == "run":
        run(a.kv, a.size, a.score_top, a.t, Path(a.pack) if a.pack else PACK,
            max_windows=a.windows, append=a.append,
            score_tail=a.score_tail, spec=a.spec,
            tag=a.tag, exps=a.exp, expert_cache=a.expert_cache,
            engine_dir=Path(a.engine_dir) if a.engine_dir else None)
    elif a.cmd == "report":
        report(a.kv, a.size)
    else:
        diff(a.kv_a, a.kv_b, a.size)


if __name__ == "__main__":
    main()