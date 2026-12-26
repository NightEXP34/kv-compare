#!/usr/bin/env python3
"""Generate publication-grade SVG figures (and 2x PNGs via rsvg-convert)
for the KV-cache quantization study. Standard library only."""

import argparse
import glob
import json
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "results", "figures")

INK = "#1E293B"
MUTED = "#64748B"
GRID = "#E2E8F0"
BLUE = "#2563EB"
TEAL = "#0F766E"
AMBER = "#D97706"
RED = "#DC2626"
VIOLET = "#7C3AED"
SLATE = "#475569"
FONT = "DejaVu Sans, Arial, sans-serif"


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def svg_open(w, h):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
    ]


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal", style=""):
    st = f' font-style="{style}"' if style else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" font-weight="{weight}"{st}>{esc(s)}</text>')


def line(x1, y1, x2, y2, stroke=GRID, width=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>')


def rect(x, y, w, h, fill, rx=0):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" rx="{rx}"/>'


def polyline(points, stroke, width=2.5):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round"/>'


def circle(x, y, r, fill, stroke="#FFFFFF", sw=1.5):
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>')


def title_block(out, w, h, title, subtitle, caption):
    out.append(text(w / 2, 34, title, size=19, anchor="middle", weight="bold"))
    out.append(text(w / 2, 56, subtitle, size=12.5, fill=MUTED, anchor="middle"))
    out.append(text(w / 2, h - 12, caption, size=10.5, fill=MUTED, anchor="middle", style="italic"))


def panel_title(out, cx, y, s):
    out.append(text(cx, y, s, size=14, anchor="middle", weight="bold"))


def save_svg(name, out, w, h):
    path = os.path.join(FIGDIR, name)
    with open(path, "w") as f:
        f.write("\n".join(out))
        f.write(f"\n</svg>\n")
    return path


def convert_png(svg_path):
    if shutil.which("rsvg-convert") is None:
        print(f"  rsvg-convert not found, skipping PNG for {os.path.basename(svg_path)}")
        return
    png_path = svg_path[:-4] + ".png"
    subprocess.run(["rsvg-convert", "-z", "2", svg_path, "-o", png_path], check=True)
    print(f"  wrote {os.path.relpath(png_path, ROOT)}")


def fig1():
    W, H = 1100, 460
    out = svg_open(W, H)
    title_block(out, W, H,
                "128k KV-Cache Footprint and Native Prefill Throughput",
                "RTX 4060 Laptop GPU (8 GB VRAM), Basalt-Ada native prefill on Qwen4-35B-A3B (IQ4_XS)",
                "Source: harness benchmark runs. Left: 128k-context KV cache footprint and resulting expert-cache slots. Right: prefill throughput vs context length.")

    schemes = ["fp16", "int8", "k8v5", "k8v4", "nvfp4"]
    gibs = [2.76, 1.55, 1.39, 1.25, 0.96]
    slots = [1159, 1922, 2021, 2107, 2292]
    colors = [SLATE, BLUE, TEAL, AMBER, VIOLET]

    px, py, pw, ph = 70, 90, 420, 270
    ymax = 3.25
    panel_title(out, px + pw / 2, 82, "Empirical 128k KV Cache Footprint (GiB)")

    for v in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        y = py + ph - (v / ymax) * ph
        out.append(line(px, y, px + pw, y))
        out.append(text(px - 8, y + 4, f"{v:.1f}", size=11, fill=MUTED, anchor="end"))

    n = len(schemes)
    slot_w = pw / n
    bar_w = slot_w * 0.52
    for i, (s, g, sl, c) in enumerate(zip(schemes, gibs, slots, colors)):
        cx = px + slot_w * (i + 0.5)
        bh = (g / ymax) * ph
        out.append(rect(cx - bar_w / 2, py + ph - bh, bar_w, bh, c, rx=3))
        out.append(text(cx, py + ph - bh - 22, f"{g:.2f} GiB", size=11.5, anchor="middle", weight="bold"))
        out.append(text(cx, py + ph - bh - 8, f"{sl} slots", size=10, fill=MUTED, anchor="middle"))
        out.append(text(cx, py + ph + 18, s, size=12, anchor="middle"))

    gains = {1: "+66%", 4: "+98%"}
    for i, g in gains.items():
        cx = px + slot_w * (i + 0.5)
        out.append(text(cx, py + ph + 36, f"{g} expert slots vs fp16", size=10, fill=TEAL, anchor="middle"))

    ctxs = ["8k", "32k", "64k", "128k"]
    series = {
        "fp16": ([2039, 2662, 2569, 1962], RED),
        "int8": ([2026, 2685, 2636, 2583], BLUE),
        "nvfp4": ([1916, 2585, 2547, 2461], TEAL),
    }
    qx, qy, qw, qh = 620, 90, 420, 270
    ymin, ymax2 = 1800, 2800
    panel_title(out, qx + qw / 2, 82, "Native Prefill Throughput (tok/s)")

    for v in range(1800, 2900, 200):
        y = qy + qh - (v - ymin) / (ymax2 - ymin) * qh
        out.append(line(qx, y, qx + qw, y))
        out.append(text(qx - 8, y + 4, str(v), size=11, fill=MUTED, anchor="end"))

    def qx_of(i):
        return qx + qw * (i + 0.5) / len(ctxs)

    def qy_of(v):
        return qy + qh - (v - ymin) / (ymax2 - ymin) * qh

    for i, c in enumerate(ctxs):
        out.append(text(qx_of(i), qy + qh + 18, c, size=12, anchor="middle"))
    out.append(text(qx + qw / 2, qy + qh + 40, "context length", size=11.5, fill=MUTED, anchor="middle"))

    for name, (vals, c) in series.items():
        pts = [(qx_of(i), qy_of(v)) for i, v in enumerate(vals)]
        out.append(polyline(pts, c))
        for (x, y), v in zip(pts, vals):
            out.append(circle(x, y, 4, c))

    out.append(text(qx_of(3) - 6, qy_of(1962) + 20, "fp16 -24%", size=11, fill=RED, anchor="end", weight="bold"))
    out.append(text(qx_of(3) + 8, qy_of(2583) - 10, "int8 +31.7%", size=11, fill=BLUE, weight="bold"))
    out.append(text(qx_of(3) + 8, qy_of(2461) + 20, "nvfp4 +25.4%", size=11, fill=TEAL, weight="bold"))

    lx = qx + 20
    for j, (name, (_, c)) in enumerate(series.items()):
        yy = qy + 14 + j * 20
        out.append(line(lx, yy - 4, lx + 22, yy - 4, stroke=c, width=3))
        out.append(circle(lx + 11, yy - 4, 3.5, c))
        out.append(text(lx + 30, yy, name, size=11.5, fill=INK))

    return save_svg("fig1_vram_prefill_cliff.svg", out, W, H)


CAT_COLORS = {
    "native": BLUE,
    "sim-parity": TEAL,
    "sim-8bit": SLATE,
    "sim-4bit-kivi": VIOLET,
    "sim-4bit-rot": AMBER,
    "sim-4bit-pre-rope": RED,
    "sim-4bit-unrot": "#94A3B8",
}


def fig2():
    W, H = 1050, 690
    out = svg_open(W, H)
    title_block(out, W, H,
                "16-Scheme Ablation at 128k Context",
                "Top-1 agreement with fp16 logits on 4092 PG-19 rows at 128k context (zoomed axis)",
                "Source: results/phase2_128k_summary.json. fp16 reference = 100% (off-scale, axis broken at 97.5%).")

    with open(os.path.join(ROOT, "results", "phase2_128k_summary.json")) as f:
        rows = json.load(f)
    rows = [r for r in rows if r["tag"] != "fp16"]
    rows.sort(key=lambda r: r["top1_vs_fp16"], reverse=True)

    xmin, xmax = 93.0, 97.5
    px, py = 250, 90
    pw, ph = 560, 470
    row_h = ph / len(rows)

    def x_of(v):
        return px + (v - xmin) / (xmax - xmin) * pw

    for v in [93.0, 93.5, 94.0, 94.5, 95.0, 95.5, 96.0, 96.5, 97.0, 97.5]:
        x = x_of(v)
        out.append(line(x, py, x, py + ph))
        out.append(text(x, py + ph + 20, f"{v:.1f}", size=11, fill=MUTED, anchor="middle"))
    out.append(text(px + pw / 2, 602, "Top-1 agreement with fp16 (%)  [zoomed axis: 93.0 - 97.5]", size=12, fill=MUTED, anchor="middle"))

    bx = px + pw + 14
    out.append(line(bx, py, bx, py + ph, stroke=MUTED, width=1, dash="4 4"))
    out.append(text(bx + 6, py + 14, "fp16 = 100%", size=10.5, fill=MUTED))
    out.append(text(bx + 6, py + 28, "(axis broken)", size=10, fill=MUTED, style="italic"))

    for i, r in enumerate(rows):
        y = py + row_h * (i + 0.5)
        c = CAT_COLORS.get(r["category"], SLATE)
        x = x_of(r["top1_vs_fp16"])
        out.append(line(px, y, x, y, stroke=c, width=2))
        out.append(circle(x, y, 5, c))
        out.append(text(px - 10, y + 4, r["tag"], size=11.5, anchor="end"))
        out.append(text(x + 10, y + 4, f'{r["top1_vs_fp16"]:.2f}% | PPL {r["ppl"]:.3f}', size=10.5, fill=MUTED))

    cats = list(CAT_COLORS.keys())
    lx0, ly0 = px - 10, 630
    for j, cat in enumerate(cats):
        col, rowi = j % 4, j // 4
        lx = lx0 + col * 190
        ly = ly0 + rowi * 20
        out.append(rect(lx, ly - 9, 12, 12, CAT_COLORS[cat], rx=2))
        out.append(text(lx + 18, ly + 1, cat, size=11, fill=INK))

    return save_svg("fig2_16scheme_128k_ablation.svg", out, W, H)


def fig3():
    W, H = 1100, 500
    out = svg_open(W, H)
    title_block(out, W, H,
                "Quality vs Context Length: Agreement and PPL Ratio",
                "PG-19 perplexity and top-1 logit agreement across 8k to 128k context",
                "Source: results/phase3_summary.json. Left: top-1 agreement with fp16. Right: PPL ratio (scheme / fp16), dashed line = parity.")

    with open(os.path.join(ROOT, "results", "phase3_summary.json")) as f:
        curves = json.load(f)["ppl_curves"]

    ctxs = ["8192", "32768", "65536", "131072"]
    ctx_labels = ["8k", "32k", "64k", "128k"]
    schemes = ["int8", "nvfp4", "int4_ch_asym", "mxfp4", "int4_tok_sym_g256", "pre_rope_nvfp4"]
    colors = {
        "int8": BLUE, "nvfp4": TEAL, "int4_ch_asym": VIOLET,
        "mxfp4": AMBER, "int4_tok_sym_g256": RED, "pre_rope_nvfp4": SLATE,
    }

    def draw_panel(px, py, pw, ph, ymin, ymax, yfmt, yticks, panel_t, metric, ref_y=None):
        panel_title(out, px + pw / 2, 82, panel_t)
        for v in yticks:
            y = py + ph - (v - ymin) / (ymax - ymin) * ph
            if ref_y is not None and abs(v - ref_y) < 1e-9:
                out.append(line(px, y, px + pw, y, stroke=MUTED, width=1.2, dash="5 4"))
            else:
                out.append(line(px, y, px + pw, y))
            out.append(text(px - 8, y + 4, yfmt(v), size=11, fill=MUTED, anchor="end"))

        def x_of(i):
            return px + pw * (i + 0.5) / len(ctxs)

        def y_of(v):
            return py + ph - (v - ymin) / (ymax - ymin) * ph

        for i, c in enumerate(ctx_labels):
            out.append(text(x_of(i), py + ph + 18, c, size=12, anchor="middle"))
        out.append(text(px + pw / 2, py + ph + 40, "context length", size=11.5, fill=MUTED, anchor="middle"))

        for s in schemes:
            vals = [curves[c][s][metric] for c in ctxs]
            pts = [(x_of(i), y_of(v)) for i, v in enumerate(vals)]
            out.append(polyline(pts, colors[s]))
            for (x, y) in pts:
                out.append(circle(x, y, 3.5, colors[s]))

    draw_panel(70, 95, 420, 265, 91.0, 97.0, lambda v: f"{v:.0f}%",
               [91, 92, 93, 94, 95, 96, 97],
               "Top-1 Agreement with fp16 (%)", "top1_pct")
    draw_panel(620, 95, 420, 265, 0.990, 1.010, lambda v: f"{v:.3f}",
               [0.990, 0.995, 1.000, 1.005, 1.010],
               "PPL Ratio vs fp16 (scheme / fp16)", "ppl_ratio", ref_y=1.0)

    lx = 130
    ly = 442
    for s in schemes:
        out.append(line(lx, ly - 4, lx + 20, ly - 4, stroke=colors[s], width=3))
        out.append(circle(lx + 10, ly - 4, 3.5, colors[s]))
        out.append(text(lx + 26, ly, s, size=10.5, fill=INK))
        lx += 26 + 8.2 * len(s) + 26

    return save_svg("fig3_context_length_curves.svg", out, W, H)


def fig4():
    W, H = 1000, 490
    out = svg_open(W, H)
    title_block(out, W, H,
                "Needle-in-a-Haystack Retrieval at 128k Context",
                "30-task NIAH suite (multi-key, multi-value, variable tracking), final 128k run",
                "Source: results/phase3_summary.json. Stacked segments show per-task-type correct counts out of 10.")

    with open(os.path.join(ROOT, "results", "phase3_summary.json")) as f:
        niah = json.load(f)["niah_final_128k"]

    order = ["fp16", "int8", "nvfp4", "int4_ch_asym", "mxfp4", "int4_tok_sym_g256", "pre_rope_nvfp4"]
    type_keys = [("multi_key", "multi-key", BLUE),
                 ("multi_value", "multi-value", TEAL),
                 ("variable_tracking", "variable tracking", AMBER)]

    px, py = 220, 105
    pw, ph = 620, 275
    xmax = 30.0
    row_h = ph / len(order)

    for v in range(0, 31, 5):
        x = px + v / xmax * pw
        out.append(line(x, py, x, py + ph))
        out.append(text(x, py + ph + 20, str(v), size=11, fill=MUTED, anchor="middle"))
    out.append(text(px + pw / 2, py + ph + 44, "correct tasks out of 30", size=12, fill=MUTED, anchor="middle"))

    for i, s in enumerate(order):
        d = niah[s]
        y = py + row_h * (i + 0.5)
        out.append(text(px - 10, y + 4, s, size=12, anchor="end"))
        x = px
        for key, _, c in type_keys:
            n = int(d["by_type"][key].split("/")[0])
            w = n / xmax * pw
            out.append(rect(x, y - row_h * 0.30, w, row_h * 0.60, c, rx=2))
            x += w
        total = d["correct"]
        out.append(text(x + 10, y + 4, f'{total}/30 ({d["acc_pct"]:.1f}%)', size=11.5, weight="bold"))

    legend_items = [("multi_key (10)", BLUE), ("multi_value (10)", TEAL), ("variable_tracking 4-hop (10)", AMBER)]
    total_w = sum(18 + 8.2 * len(lbl) + 30 for lbl, _ in legend_items)
    lx = (W - total_w) / 2
    ly = 82
    for lbl, c in legend_items:
        out.append(rect(lx, ly - 9, 12, 12, c, rx=2))
        out.append(text(lx + 18, ly + 1, lbl, size=11, fill=INK))
        lx += 18 + 8.2 * len(lbl) + 30

    return save_svg("fig4_niah_128k_retrieval.svg", out, W, H)


def main():
    parser = argparse.ArgumentParser(description="Generate study figures into results/figures/.")
    parser.add_argument("--sync-dir", metavar="PATH", help="Optional directory to copy fig*.png into after generation.")
    args = parser.parse_args()

    os.makedirs(FIGDIR, exist_ok=True)
    for fn in (fig1, fig2, fig3, fig4):
        svg = fn()
        print(f"wrote {os.path.relpath(svg, ROOT)}")
        convert_png(svg)

    if args.sync_dir:
        os.makedirs(args.sync_dir, exist_ok=True)
        for png in glob.glob(os.path.join(FIGDIR, "fig*.png")):
            shutil.copy2(png, os.path.join(args.sync_dir, os.path.basename(png)))
        print(f"synced PNGs to {args.sync_dir}")


if __name__ == "__main__":
    main()