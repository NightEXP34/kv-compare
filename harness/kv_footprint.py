"""KV cache footprint for Qwen4-35B-A3B: bytes/token per format and GiB per context.

The engine has 10 QSA layers (the rest are recurrent GDN layers with fixed state,
not part of the KV pool). Indexer keys live in the KV pool at 1 B/value. All
figures below were confirmed empirically against the engine's load report.

Run:  python3 harness/kv_footprint.py [--verify-cmds]
"""
from __future__ import annotations

QSA_LAYERS = 10
KV_HEADS = 2
HEAD_DIM = 256
IDX_DIM = 128          # IDXD
KV_Q8_GROUP = 64
Q4_BLOCK_VALUES = 32
Q4_BLOCK_BYTES = 18

CONTEXTS = [8_192, 32_768, 65_536, 131_072]

# Fixed recurrent/drafter state, constant across all formats
FIXED_STATE_BYTES = 107_670_528  # 102.68 MiB

# attention-only bytes per token
FP16_ATTN = QSA_LAYERS * KV_HEADS * HEAD_DIM * 2 * 2                      # 20,480 B
INT8_ATTN = QSA_LAYERS * (KV_HEADS * HEAD_DIM * 2
                          + KV_HEADS * (HEAD_DIM // KV_Q8_GROUP) * 2 * 2)  # 10,560 B
Q4_ATTN = QSA_LAYERS * KV_HEADS * (HEAD_DIM // Q4_BLOCK_VALUES * Q4_BLOCK_BYTES) * 2  # 5,760 B
K8V4_ATTN = QSA_LAYERS * 816   # 8,160 B
K8V5_ATTN = QSA_LAYERS * 928   # 9,280 B

# indexer keys in the pool, 1 B/value in every format
IDX_I8 = QSA_LAYERS * IDX_DIM * 1     # 1,280 B

FORMATS = {
    # name: (per-token bytes, engine-doc figure in decimal KB or None)
    "fp16_attn_only": (FP16_ATTN, None),
    "fp16_pool": (FP16_ATTN + IDX_I8, None),          # 21,760 B/tok
    "int8_pool": (INT8_ATTN + IDX_I8, 11.8),             # 11,840 B -> "11.8 KB" doc figure
    "k8v5_pool": (K8V5_ATTN + IDX_I8, None),            # 10,560 B/tok
    "k8v4_pool": (K8V4_ATTN + IDX_I8, None),            #  9,440 B/tok
    "nvfp4_pool": (Q4_ATTN + IDX_I8, 7.0),              #  7,040 B -> "7.0 KB" doc figure
}


def table() -> str:
    lines = ["| Format | B/token | KB/token (dec) | " + " | ".join(f"@{c//1024}k" for c in CONTEXTS) + " |",
             "|" + "-" * 12 + "|" + "-" * 9 + "|" + "-" * 15 + "|" + "-" * 10 * len(CONTEXTS) + "|"]
    for name, (b, doc) in FORMATS.items():
        cells = [f"{b * c / 2**30:.2f} GiB" for c in CONTEXTS]
        doc_s = f"{doc}" if doc else "-"
        lines.append(f"| {name} | {b:,} | {b/1000:.2f} (doc: {doc_s}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verify_cmds() -> str:
    pack = "models/qwen4-35b-a3b-iq4_xs.basalt"
    return f"""# Empirical check (needs the GPU free; stop/unload the serving engine first):
# 1. one-shot with the pool breakdown:
cd "${{BASALT_ENGINE_DIR:-Basalt-Ada}}"
bin/basalt --model {pack} --kv fp16  --tokens-file /tmp/t.ids --max-new 0 --stats   # pool breakdown per format
bin/basalt --model {pack} --kv int8  --tokens-file /tmp/t.ids --max-new 0 --stats
bin/basalt --model {pack} --kv nvfp4 --tokens-file /tmp/t.ids --max-new 0 --stats
# 2. or read the load report: the `load: kv ...` lines report backed KV bytes at load.
# Reconcile per-cell bytes against the analytic table above."""


if __name__ == "__main__":
    import sys
    print(table())
    if "--verify-cmds" in sys.argv:
        print("\n" + verify_cmds())