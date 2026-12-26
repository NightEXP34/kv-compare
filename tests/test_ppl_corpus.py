"""Unit tests for harness/ppl.py and harness/corpus.py (stdlib unittest only)."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

import corpus  # noqa: E402
import ppl  # noqa: E402


class TestFindWindows(unittest.TestCase):
    def test_finds_npy(self):
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            np.save(wdir / "window_0001.npy", np.arange(4, dtype=np.int32))
            np.save(wdir / "window_0000.npy", np.arange(4, dtype=np.int32))
            found = ppl.find_windows(wdir)
            self.assertEqual([p.name for p in found],
                             ["window_0000.npy", "window_0001.npy"])

    def test_falls_back_to_ids_npy(self):
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            np.save(wdir / "window_0000.ids.npy", np.arange(4, dtype=np.int32))
            found = ppl.find_windows(wdir)
            self.assertEqual([p.name for p in found], ["window_0000.ids.npy"])

    def test_falls_back_to_ids(self):
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td)
            (wdir / "window_0000.ids").write_bytes(b"legacy-ids")
            found = ppl.find_windows(wdir)
            self.assertEqual([p.name for p in found], ["window_0000.ids"])

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(ppl.find_windows(Path(td)), [])


class TestParseRowsAndWindowPpl(unittest.TestCase):
    def test_parse_rows_and_ppl_exact(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.tsv"
            path.write_text(
                "0 101 -1.5 -1.4 101:-1.5 202:-0.2\n"
                "1 202 -2.5 -2.4 202:-2.5 101:-0.1\n"
                "garbage line\n"
            )
            rows = ppl.parse_rows(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["pos"], 0)
            self.assertEqual(rows[0]["target"], 101)
            self.assertAlmostEqual(rows[0]["lp_target"], -1.5)
            self.assertEqual(rows[1]["top1"], 202)
            expected = math.exp((1.5 + 2.5) / 2)
            self.assertAlmostEqual(ppl.window_ppl(rows), expected)

    def test_window_ppl_empty(self):
        self.assertTrue(math.isnan(ppl.window_ppl([])))


class TestReportSplit(unittest.TestCase):
    def test_two_windows_split(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            raw = results / "raw"
            raw.mkdir(parents=True)
            rows = raw / "ppl_rows_kv_8.tsv"
            # window 1: pos 0,1 with lp -1.0; window 2: pos 0,1 with lp -3.0
            rows.write_text(
                "0 10 -1.0 -0.9 10:-1.0\n"
                "1 11 -1.0 -0.9 11:-1.0\n"
                "0 20 -3.0 -2.9 20:-3.0\n"
                "1 21 -3.0 -2.9 21:-3.0\n"
            )
            with mock.patch.object(ppl, "RESULTS", results), \
                 mock.patch.object(ppl, "WINDOWS", results):
                ppl.report("kv", 8)
            import json
            summary = json.loads((results / "ppl" / "ppl_kv_8.json").read_text())
            self.assertEqual(summary["windows"], 2)
            self.assertEqual(len(summary["ppl_per_window"]), 2)
            self.assertAlmostEqual(summary["ppl_per_window"][0], math.exp(1.0))
            self.assertAlmostEqual(summary["ppl_per_window"][1], math.exp(3.0))


class TestDiffSign(unittest.TestCase):
    def test_worse_b_gives_positive_dNLL(self):
        with tempfile.TemporaryDirectory() as td:
            results = Path(td)
            raw = results / "raw"
            raw.mkdir(parents=True)
            # kv_a: lp_target -1.0 (better); kv_b: lp_target -2.0 (worse)
            (raw / "ppl_rows_a_8.tsv").write_text(
                "0 10 -1.0 -0.9 10:-1.0\n1 11 -1.0 -0.9 11:-1.0\n")
            (raw / "ppl_rows_b_8.tsv").write_text(
                "0 10 -2.0 -1.9 10:-2.0\n1 11 -2.0 -1.9 11:-2.0\n")
            with mock.patch.object(ppl, "RESULTS", results):
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    ppl.diff("a", "b", 8)
            import json
            out = json.loads((results / "ppl" / "ppl_diff_a_vs_b_8.json").read_text())
            self.assertGreater(out["mean_dNLL(b-a)"], 0)
            self.assertAlmostEqual(out["mean_dNLL(b-a)"], 1.0)
            self.assertGreater(out["ppl_ratio"], 1.0)
            self.assertGreater(out["ppl_b"], out["ppl_a"])
            self.assertAlmostEqual(out["ppl_a"], math.exp(1.0))
            self.assertAlmostEqual(out["ppl_b"], math.exp(2.0))


class TestRunCliArgs(unittest.TestCase):
    """CLI parsing of the fake-quant flags: --tag, --exp, --expert-cache."""

    def _parse(self, argv):
        return ppl.build_parser().parse_args(argv)

    def test_defaults_backward_compatible(self):
        a = self._parse(["run", "--kv", "fp16", "--size", "131072"])
        self.assertIsNone(a.tag)
        self.assertIsNone(a.exp)
        self.assertIsNone(a.expert_cache)

    def test_tag_exp_expert_cache_parsed(self):
        a = self._parse(["run", "--kv", "fp16", "--size", "131072",
                         "--tag", "sim_nvfp4",
                         "--exp", "kv_sim=2", "--exp", "fake_quant=1",
                         "--expert-cache", "64"])
        self.assertEqual(a.tag, "sim_nvfp4")
        self.assertEqual(a.exp, ["kv_sim=2", "fake_quant=1"])
        self.assertEqual(a.expert_cache, 64)

    def test_run_signature_accepts_new_kwargs(self):
        import inspect
        sig = inspect.signature(ppl.run)
        self.assertIn("tag", sig.parameters)
        self.assertIn("exps", sig.parameters)
        self.assertIn("expert_cache", sig.parameters)
        self.assertIsNone(sig.parameters["tag"].default)
        self.assertIsNone(sig.parameters["exps"].default)
        self.assertIsNone(sig.parameters["expert_cache"].default)


class TestCorpusBuildWindows(unittest.TestCase):
    def test_build_saves_npy_discoverable(self):
        with tempfile.TemporaryDirectory() as td:
            wroot = Path(td)
            texts = {"bookA": "x" * 100}
            ids = list(range(100))

            class FakeClient:
                def tokenize_chunks(self, text):
                    return ids

                def tokenize(self, text):
                    return [1, 2]

            with mock.patch.object(corpus, "WINDOWS_DIR", wroot), \
                 mock.patch.object(corpus, "book_lengths",
                                   return_value=[("bookA", "url", 100000)]), \
                 mock.patch.object(corpus, "load_book_texts",
                                   return_value=dict(texts)):
                corpus.build_windows(FakeClient(), [10], 3, concat=False)
            outdir = wroot / "10"
            self.assertTrue(outdir.is_dir())
            found = ppl.find_windows(outdir)
            self.assertEqual(len(found), 3)
            self.assertTrue(all(p.suffix == ".npy" for p in found))
            loaded = np.load(found[0])
            self.assertEqual(loaded.dtype, np.int32)
            self.assertEqual(loaded.tolist(), list(range(10)))


class TestCorpusDictionaryFiltering(unittest.TestCase):
    def test_dictionaries_excluded_by_default_and_round_robin(self):
        """Dictionaries are excluded by default; 4 windows across 4 books pick
        1 distinct book per window (round-robin), not 4 slices of book 0."""
        with tempfile.TemporaryDirectory() as td:
            wroot = Path(td)
            # 4 non-dict books + 1 dictionary book, all long enough
            book_lengths_return = [
                ("Webster's Unabridged Dictionary", "url_dict", 500000),
                ("Pride and Prejudice", "url_a", 400000),
                ("Moby Dick", "url_b", 300000),
                ("War and Peace", "url_c", 200000),
                ("Les Miserables", "url_d", 100000),
            ]
            texts = {
                "Webster's Unabridged Dictionary": "d" * 500000,
                "Pride and Prejudice": "a" * 400000,
                "Moby Dick": "b" * 300000,
                "War and Peace": "c" * 200000,
                "Les Miserables": "d" * 100000,
            }
            # Each book tokenizes to a list of unique ids so we can trace origin
            def make_ids(char):
                return [ord(char)] * 100000

            class FakeClient:
                def tokenize_chunks(self, text):
                    return make_ids(text[0])

                def tokenize(self, text):
                    return [1, 2]

            with mock.patch.object(corpus, "WINDOWS_DIR", wroot), \
                 mock.patch.object(corpus, "book_lengths",
                                   return_value=book_lengths_return), \
                 mock.patch.object(corpus, "load_book_texts",
                                   return_value=texts):
                corpus.build_windows(FakeClient(), [10], 4, concat=False)

            outdir = wroot / "10"
            self.assertTrue(outdir.is_dir())
            found = ppl.find_windows(outdir)
            self.assertEqual(len(found), 4)

            # Check metadata: dictionary should be excluded, and each window
            # should come from a distinct book (round-robin)
            import json
            books_used = []
            for p in found:
                meta_path = p.with_suffix(".meta.json")
                meta = json.loads(meta_path.read_text())
                books_used.append(meta["book"])

            # Dictionary must not appear
            self.assertNotIn("Webster's Unabridged Dictionary", books_used)
            # All 4 windows should be from distinct books
            self.assertEqual(len(set(books_used)), 4,
                             f"Expected 4 distinct books, got: {books_used}")


if __name__ == "__main__":
    unittest.main()
