"""Corpus preparation: fetch books, tokenize, and build fixed-size token windows.

Windows are saved as `corpus/windows/{size}/window_{NNNN}.npy` (int32 token ids)
plus a `window_{NNNN}.meta.json` sidecar recording provenance (book, url, offset).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOWS_DIR = ROOT / "corpus" / "windows"
PG19_DIR = ROOT / "corpus" / "pg19"

# Books whose titles look like dictionaries are excluded from window sampling.
DICTIONARY_MARKERS = ("dictionary", "thesaurus", "glossary", "lexicon")


def is_dictionary(title: str) -> bool:
    t = title.lower()
    return any(m in t for m in DICTIONARY_MARKERS)


def _pg19_tables():
    """Yield (path, table) for every parquet file in PG19_DIR, sorted by name."""
    import pyarrow.parquet as pq
    for path in sorted(PG19_DIR.glob("*.parquet")):
        names = pq.read_schema(path).names
        cols = ["short_book_title", "url", "text"] if "url" in names \
            else ["short_book_title", "text"]
        yield path, pq.read_table(path, columns=cols)


def book_lengths(client=None, books=None) -> list[tuple[str, str, int]]:
    """Return [(title, url, char_length)] for each book.

    If `books` is passed explicitly (list of dicts/strings, e.g. for unit tests),
    the legacy placeholder behavior is kept for that argument. Otherwise the
    PG-19 parquet files under PG19_DIR are scanned directly.
    """
    if books is not None:
        out = []
        for b in books:
            title = b.get("title", "") if isinstance(b, dict) else str(b)
            url = b.get("url", "") if isinstance(b, dict) else ""
            out.append((title, url, 0))
        return out
    out = []
    for _path, table in _pg19_tables():
        titles = table.column("short_book_title").to_pylist()
        texts = table.column("text").to_pylist()
        urls = table.column("url").to_pylist() if "url" in table.column_names \
            else [""] * len(titles)
        for title, url, text in zip(titles, urls, texts):
            out.append((title, url or "", len(text or "")))
    return out


def load_book_texts(*args) -> dict[str, str]:
    """Return {title: text} for the requested titles, read from PG-19 parquets.

    Accepts either `load_book_texts(titles)` or `load_book_texts(client, titles)`
    (the client is ignored; kept for unit-test compatibility).
    """
    titles = set(args[-1])
    out: dict[str, str] = {}
    for _path, table in _pg19_tables():
        for title, text in zip(table.column("short_book_title").to_pylist(),
                               table.column("text").to_pylist()):
            if title in titles and title not in out:
                out[title] = text or ""
    return out


def build_windows(client, sizes: list[int], n_windows: int, concat: bool = True):
    """Build `n_windows` token windows per size under WINDOWS_DIR/{size}/.

    Dictionaries are excluded. Windows are assigned round-robin across the
    remaining books so each window comes from a distinct book when possible.
    """
    import numpy as np

    lengths = book_lengths(client)
    lengths = [e for e in lengths if not is_dictionary(e[0])]
    if not lengths:
        raise SystemExit("no usable books (all dictionaries?)")
    texts = load_book_texts(client, [e[0] for e in lengths])
    for size in sizes:
        outdir = WINDOWS_DIR / str(size)
        outdir.mkdir(parents=True, exist_ok=True)
        for i in range(n_windows):
            title, url, _ = lengths[i % len(lengths)]
            ids = client.tokenize_chunks(texts.get(title, ""))[:size]
            if len(ids) < size and concat:
                ids = (ids * (size // max(1, len(ids)) + 1))[:size]
            npy = outdir / f"window_{i:04d}.npy"
            np.save(npy, np.asarray(ids, dtype=np.int32))
            meta = {"book": title, "url": url, "size": size, "index": i}
            npy.with_suffix(".meta.json").write_text(json.dumps(meta))