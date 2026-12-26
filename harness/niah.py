"""Needle-in-a-Haystack generator: ID/EN x {multi_key, multi_value, variable_tracking}.

Records: results/niah/niah_{set}.jsonl + corpus/niah/context_{id}.txt. Each record carries the
haystack file, the needle text, the question, the answer, and the intended depth fraction;
`--measure` fills depth_actual by tokenizing the rendered context through the engine.

Evaluation sends `context + question` greedily (raw completions, temperature 0) and scores
by normalized containment of the answer. Works against any Basalt server instance, so the
same set scores fp16 (live server) and int8/nvfp4 (research server instances).

CLI:
  python3 harness/niah.py generate --set sanity            # 12 samples (2 lang x 3 type x 2 depth)
  python3 harness/niah.py generate --set final             # 30 samples (2 x 3 x 5 depth)
  python3 harness/niah.py measure  --set sanity
  python3 harness/niah.py evaluate --set sanity --kv fp16 --base http://localhost:8080
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CTX_DIR = ROOT / "corpus" / "niah"
WP_CACHE = ROOT / "corpus" / "wikipedia_id.jsonl"

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

SIZES = {
    # set: (depths, needles_per_type, fillers)
    "sanity": ([0.25, 0.75], 1, 8),
    "final": ([0.1, 0.3, 0.5, 0.7, 0.9], 1, 16),
}

FACILITIES_EN = ["Northgate Depot", "Rivermouth Lab", "Eastfield Annex", "Harborline Station",
                 "Westbrook Archive", "Summit Ridge Camp", "Old Mill House", "Lantern Quay"]
FACILITIES_ID = ["Gudang Northgate", "Laboratorium Rivermouth", "Aneks Eastfield",
                 "Stasiun Harborline", "Arsip Westbrook", "Kem Summit Ridge",
                 "Rumah Kincir Lama", "Dermaga Lantern"]
DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DAYS_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]

VAR_CHAINS = {"en": ("alpha", "beta", "gamma", "delta"),
              "id": ("alfa", "beta", "gama", "delta")}

TEMPLATES = {
    "en": {
        "multi_key": ("CATALOG ENTRY: the reference number for {fac} is {code}, and the inventory review is scheduled on {day}.",
                      "According to the catalog entry in the document above, what is the reference number for {fac}? Answer with the reference number only."),
        "multi_value": ("CATALOG ENTRY: the reference number for {fac} is {code}.",
                        "According to the catalog entries in the document above, what are all the reference numbers for {fac}? Answer with the reference numbers only."),
        "variable_tracking": {
            "first": "ASSIGNMENT LOG: variable {v1} is assigned the value {code}.",
            "follow": "ASSIGNMENT LOG: variable {dst} is assigned the same value as {src}.",
            "question": ("According to the assignment logs in the document above, "
                         "what is the value of variable {v4}? Answer with the value only."),
        },
    },
    "id": {
        "multi_key": ("CATATAN KATALOG: nomor referensi untuk {fac} adalah {code}, dan peninjauan inventaris dijadwalkan pada hari {day}.",
                      "Berdasarkan catatan katalog pada dokumen di atas, berapakah nomor referensi untuk {fac}? Jawab dengan nomor referensinya saja."),
        "multi_value": ("CATATAN KATALOG: nomor referensi untuk {fac} adalah {code}.",
                        "Berdasarkan catatan katalog pada dokumen di atas, sebutkan semua nomor referensi untuk {fac}? Jawab dengan nomor-nomor referensinya saja."),
        "variable_tracking": {
            "first": "CATATAN PENUGASAN: variabel {v1} diberi nilai {code}.",
            "follow": "CATATAN PENUGASAN: variabel {dst} diberi nilai yang sama dengan {src}.",
            "question": ("Berdasarkan catatan penugasan pada dokumen di atas, "
                         "berapakah nilai variabel {v4}? Jawab dengan nilainya saja."),
        },
    },
}


def _code(rng): return f"{rng.randint(1000, 9999)}-{rng.choice('AXLKMR')}{rng.randint(10, 99)}"


def _needle(rng, lang, ntype, fac=None, day=None):
    """Return (needle_text, question, answer, slots)."""
    t = TEMPLATES[lang][ntype]
    fac = fac or (rng.choice(FACILITIES_EN if lang == "en" else FACILITIES_ID))
    code = _code(rng)
    day = day or rng.choice(DAYS_EN if lang == "en" else DAYS_ID)
    if ntype == "variable_tracking":
        v1, v2, v3, v4 = VAR_CHAINS[lang]
        slots = dict(v1=v1, v2=v2, v3=v3, v4=v4, code=code)
        # needle = first hop only; the remaining hops are inserted by generate()
        return t["first"].format(**slots), t["question"].format(**slots), code, slots
    slots = dict(fac=fac, code=code, day=day)
    return t[0].format(**slots), t[1].format(**slots), code, slots


def _haystack_en(rng, min_chars: int) -> tuple[str, str]:
    """PG-19 book text trimmed to ~min_chars (longest books in corpus/pg19)."""
    from corpus import book_lengths, load_book_texts
    lengths = sorted(book_lengths(), key=lambda x: -x[2])
    # Exclude dictionary books to use natural prose instead
    non_dict = [t for t, u, l in lengths if "dictionary" not in t.lower()]
    pool = non_dict if non_dict else [t for t, u, l in lengths]
    pick = [t for t, u, l in lengths if t in pool and l >= min_chars][:2] or [pool[0]]
    texts = load_book_texts(set(pick))
    return _trim("\n\n".join(texts[t] for t in pick), min_chars), pick[0]


def _trim(text: str, limit: int) -> str:
    """Cut to `limit` chars at a paragraph boundary."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", 0, limit)
    return text[:cut if cut > limit // 2 else limit]


def _haystack_id(rng, min_chars: int) -> tuple[str, str]:
    """Indonesian Wikipedia extracts (cached); falls back to EN haystack with a warning."""
    titles = ["Jakarta", "Indonesia", "Perang_Merdeka_Indonesia", "Pendidikan_di_Indonesia",
              "Bahasa_Indonesia", "Geografi_Indonesia", "Ekonomi_Indonesia", "Sejarah_Jawa",
              "Demografi_Indonesia", "Pertanian_di_Indonesia", "Transportasi_di_Jakarta",
              "Kesehatan_di_Indonesia", "Olahraga_di_Indonesia", "Wisata_Budi_Artis",
              "Masyarakat_Indonesia", "Hukum_di_Indonesia", "Pariwisata_Indonesia",
              "Industri_Kreatif_di_Indonesia", "Kebangkitan_Nasional_Indonesia",
              "Geopolitik_Asia_Tenggara", "Iklim_di_Indonesia", "Tata_Negara_Indonesia",
              "Sistem_Pendidikan_Indonesia", "Sejarah_Kolonialisme_Belanda",
              "Perdagangan_Maritim_Indonesia", "Kearifan_Local_Nusantara",
              "Keanekaragaman_Hayati_Indonesia", "Desentralisasi_Indonesia",
              "Urbanisasi_di_Jawa", "Kultur_Populer_Indonesia"]
    cache = {}
    if WP_CACHE.exists():
        for line in WP_CACHE.read_text().splitlines():
            r = json.loads(line)
            cache[r["title"]] = r["text"]
    missing = [t for t in titles if t not in cache]
    if missing and not cache:
        # Only fetch when the cache is empty: one batched request avoids HTTP 429 delays,
        # and the extracts API returns empty extracts for most pages in per-title batches.
        try:
            for t in missing:
                url = ("https://id.wikipedia.org/w/api.php?action=query&prop=extracts"
                       f"&format=json&explaintext=1&redirects=1&titles={t}")
                try:
                    with urllib.request.urlopen(
                            urllib.request.Request(url, headers={"User-Agent": "kv-research/0.1"}),
                            timeout=60) as r:
                        data = json.loads(r.read())
                    for p in data.get("query", {}).get("pages", {}).values():
                        if p.get("extract"):
                            cache[p["title"]] = p["extract"]
                except Exception as e:
                    print(f"WARN: fetch {t} failed ({e})", flush=True)
            with open(WP_CACHE, "w") as f:
                for t, x in cache.items():
                    f.write(json.dumps({"title": t, "text": x}) + "\n")
        except Exception as e:
            print(f"WARN: wikipedia fetch failed ({e}); ID haystack falls back to EN text", flush=True)
    texts = [cache[t] for t in titles if t in cache and cache[t]]
    joined = "\n\n".join(texts)
    if len(joined) < min_chars:
        print(f"WARN: ID haystack short ({len(joined):,} < {min_chars:,}); padding with EN book", flush=True)
        en, _ = _haystack_en(rng, min_chars - len(joined))
        joined = joined + "\n\n" + en
    return _trim(joined, min_chars), "wikipedia_id(+pg19)"


def fit_haystack_tokens(client, text: str, target_tokens: int) -> str:
    """Trim `text` so it tokenizes to at most `target_tokens` tokens."""
    ids = client.tokenize_chunks(text)
    if len(ids) > target_tokens:
        return client.detokenize(ids[:target_tokens])
    return text


def generate(set_name: str, measure: bool, target_tokens: int = 131072,
             base: str = "http://localhost:8080"):
    depths, _, n_fillers = SIZES[set_name]
    rng = random.Random(20261216)
    CTX_DIR.mkdir(parents=True, exist_ok=True)
    niah_dir = RESULTS / "niah"
    niah_dir.mkdir(parents=True, exist_ok=True)
    dest = niah_dir / f"niah_{set_name}.jsonl"
    records = []
    client = None
    if measure:
        from engine_api import BasaltClient
        client = BasaltClient(base=base)
    # 5 chars/token is a conservative lower bound on tokens-per-char, so even dense text
    # yields enough tokens for the target context.
    min_chars = target_tokens * 5
    for lang in ("en", "id"):
        haystack, source = (_haystack_en(rng, min_chars) if lang == "en"
                            else _haystack_id(rng, min_chars))
        if measure:
            haystack = fit_haystack_tokens(client, haystack, target_tokens - 512)
        else:
            haystack = _trim(haystack, target_tokens * 3)
        for ntype in ("multi_key", "multi_value", "variable_tracking"):
            for depth in depths:
                rid = f"{set_name}-{lang}-{ntype}-{int(depth*100):02d}"
                fac = rng.choice(FACILITIES_EN if lang == "en" else FACILITIES_ID)
                needle, question, answer, slots = _needle(rng, lang, ntype, fac=fac)
                pos = int(len(haystack) * depth)
                ins = [(pos, needle + " ")]
                answers = [answer]
                if ntype == "multi_value":
                    # RULER multi_value: 3 records for the SAME facility, 3 distinct codes.
                    # ins already has the first record (needle) at depth; add 2 more.
                    codes = [answer]
                    while len(codes) < 3:
                        c = _code(rng)
                        if c not in codes:
                            codes.append(c)
                    for c, d in zip(codes[1:], (max(0.05, depth - 0.08),
                                                min(0.95, depth + 0.08))):
                        m_needle = TEMPLATES[lang]["multi_value"][0].format(fac=fac, code=c, day="")
                        ins.append((int(len(haystack) * d), m_needle + " "))
                    answer = ", ".join(codes)
                    answers = codes
                if ntype == "variable_tracking":
                    # RULER-style 4-hop variable assignment chain (no arithmetic):
                    # hop 1 (needle, v1 = code) is already in ins at `depth`;
                    # hops 2-4 follow at scattered depths so the model must trace
                    # the chain across long context.
                    v1, v2, v3, v4 = VAR_CHAINS[lang]
                    tmpl = TEMPLATES[lang]["variable_tracking"]
                    hop2_depth = min(0.96, depth + 0.04) if depth <= 0.80 \
                        else max(0.04, depth - 0.12)
                    hop3_depth = min(0.97, hop2_depth + 0.04)
                    hop4_depth = min(0.98, hop3_depth + 0.04)
                    hops = [(hop2_depth, tmpl["follow"].format(dst=v2, src=v1)),
                            (hop3_depth, tmpl["follow"].format(dst=v3, src=v2)),
                            (hop4_depth, tmpl["follow"].format(dst=v4, src=v3))]
                    target_positions = [pos] + [int(len(haystack) * d) for d, _ in hops]
                    for d, txt in hops:
                        ins.append((int(len(haystack) * d), txt + " "))
                    # 2 distractor chains with different codes, kept far from the target hops
                    used_codes = {answer}
                    for dst, src in (("omega", "sigma"), ("kappa", "theta")):
                        c = _code(rng)
                        while c in used_codes:
                            c = _code(rng)
                        used_codes.add(c)
                        fpos = rng.randrange(len(haystack))
                        while any(abs(fpos - tp) < 2000 for tp in target_positions):
                            fpos = rng.randrange(len(haystack))
                        ins.append((fpos, tmpl["first"].format(v1=src, code=c) + " "))
                        ins.append((fpos, tmpl["follow"].format(dst=dst, src=src) + " "))
                if ntype in ("multi_key", "multi_value"):
                    # distractor records for OTHER facilities, scattered in the haystack
                    facs = FACILITIES_EN if lang == "en" else FACILITIES_ID
                    for i in range(n_fillers):
                        other = rng.choice(facs)
                        f_needle, _, f_ans, _ = _needle(
                            rng, lang, "multi_key", fac=f"{other}-{i:02d}")
                        if (f_ans in codes) if ntype == "multi_value" else (f_ans == answer):
                            continue
                        fpos = rng.randrange(len(haystack))
                        if abs(fpos - pos) < 2000:   # keep fillers away from the target needle
                            fpos = (fpos + 4000) % len(haystack)
                        ins.append((fpos, f_needle + " "))
                ins.sort()
                chunks, last = [], 0
                for p, txt in ins:
                    chunks.append(haystack[last:p])
                    chunks.append(txt)
                    last = p
                chunks.append(haystack[last:])
                context = "".join(chunks)
                ctx_file = CTX_DIR / f"context_{rid}.txt"
                ctx_file.write_text(context)
                rec = {"id": rid, "lang": lang, "type": ntype, "depth_target": depth,
                       "question": question, "answer": answer, "answers": answers,
                       "needle": needle,
                       "slots": {k: str(v) for k, v in slots.items()},
                       "haystack_source": source,
                       "context_file": ctx_file.relative_to(ROOT).as_posix()
                       if ctx_file.is_relative_to(ROOT) else str(ctx_file),
                       "context_chars": len(context), "depth_actual": None}
                if measure:
                    ids = client.tokenize_chunks(context)
                    # needle depth = token position of the needle start in the context
                    pre = client.tokenize_chunks(context[:context.index(needle)])
                    rec["context_tokens"] = len(ids)
                    rec["needle_token_pos"] = len(pre)
                    rec["depth_actual"] = round(len(pre) / max(1, len(ids)), 3)
                records.append(rec)
                print(f"{rid}: {len(context):,} chars, answer={answer!r}", flush=True)
    with open(dest, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(records)} records -> {dest}")


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", "", s.lower())).strip()


def evaluate(set_name: str, base: str, model: str, max_tokens: int,
             kv: str = None, out: str = None):
    from engine_api import BasaltClient
    client = BasaltClient(base=base, model=model)
    niah_dir = RESULTS / "niah"
    niah_dir.mkdir(parents=True, exist_ok=True)
    dest = niah_dir / f"niah_{set_name}.jsonl"
    recs = [json.loads(l) for l in dest.read_text().splitlines()]
    if kv is None:
        kv = client.engine_info().get("kv", "unknown")
    out_path = Path(out) if out else niah_dir / f"niah_eval_{set_name}_{kv}.jsonl"
    correct = 0
    with open(out_path, "w") as out:
        for r in recs:
            ctx_path = Path(r["context_file"])
            if not ctx_path.is_absolute():
                ctx_path = ROOT / ctx_path
            context = ctx_path.read_text()
            if r["lang"] == "id":
                user_prompt = f"Dokumen:\n{context.rstrip()}\n\nPertanyaan: {r['question']}"
            else:
                user_prompt = f"Document:\n{context.rstrip()}\n\nQuestion: {r['question']}"
            messages = [{"role": "system", "content": "You are a precise reading-comprehension assistant. Extract or compute the exact requested answer from the provided document. Reply with the answer only."}, {"role": "user", "content": user_prompt}]
            t0 = time.time()
            resp = client.chat(messages, max_tokens=max_tokens, reasoning_effort="none")
            text = resp["choices"][0]["message"].get("content") or ""
            expected = r.get("answers") or [r["answer"]]
            ok = all(normalize(a) in normalize(text) for a in expected)
            correct += ok
            row = {**{k: r[k] for k in ("id", "lang", "type", "depth_target", "depth_actual",
                                        "answer")},
                   "response": text[:200], "correct": ok, "kv": kv,
                   "seconds": round(time.time() - t0, 1)}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{r['id']}: {'PASS' if ok else 'FAIL'} ({row['seconds']}s) {text[:60]!r}", flush=True)
    print(f"\naccuracy: {correct}/{len(recs)} = {correct/len(recs):.1%}  (kv={kv}) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--set", default="sanity", choices=list(SIZES))
    g.add_argument("--measure", action="store_true")
    g.add_argument("--tokens", type=int, default=131072)
    g.add_argument("--base", default="http://localhost:8080")
    e = sub.add_parser("evaluate")
    e.add_argument("--set", default="sanity", choices=list(SIZES))
    e.add_argument("--base", default="http://localhost:8080")
    e.add_argument("--model", default="qwen4-35b-a3b-iq4_xs")
    e.add_argument("--max-tokens", type=int, default=128)
    e.add_argument("--kv", default=None)
    e.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a.set, a.measure, a.tokens, a.base)
    else:
        evaluate(a.set, a.base, a.model, a.max_tokens, a.kv, a.out)


if __name__ == "__main__":
    main()