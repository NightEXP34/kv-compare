"""Unit tests for harness/niah.py and harness/engine_api.py (mocked client, no network)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))

import engine_api  # noqa: E402
import niah  # noqa: E402


def _run_generate(tmpdir):
    """Run generate() with patched dirs and haystacks; return records."""
    with mock.patch.object(niah, "RESULTS", Path(tmpdir)), \
         mock.patch.object(niah, "CTX_DIR", Path(tmpdir) / "ctx"), \
         mock.patch.object(niah, "_haystack_en",
                           return_value=("HAY " * 5000, "fake-en")), \
         mock.patch.object(niah, "_haystack_id",
                           return_value=("HAY " * 5000, "fake-id")):
        niah.generate("sanity", measure=False, target_tokens=100000)
    recs = [json.loads(l) for l in
            (Path(tmpdir) / "niah" / "niah_sanity.jsonl").read_text().splitlines()]
    return recs


class TestEngineInfoFallback(unittest.TestCase):
    def test_falls_back_to_v1_models_when_monitor_raises(self):
        client = engine_api.BasaltClient(model="m1")

        def fake_get(path):
            if path == "/api/monitor":
                raise OSError("connection refused")
            if path == "/v1/models":
                return {"data": [
                    {"id": "other", "basalt": {"kv": "fp16"}, "meta": {"n_ctx": 1}},
                    {"id": "m1", "basalt": {"kv": "int8", "extra": 1},
                     "meta": {"n_ctx": 160000}},
                ]}
            raise AssertionError(path)

        with mock.patch.object(client, "_get", side_effect=fake_get):
            info = client.engine_info()
        self.assertEqual(info["kv"], "int8")
        self.assertEqual(info["n_ctx"], 160000)
        self.assertEqual(info["extra"], 1)

    def test_falls_back_when_monitor_has_no_kv(self):
        client = engine_api.BasaltClient(model="m1")

        def fake_get(path):
            if path == "/api/monitor":
                return {"engine": {"status": "ok"}}
            return {"data": [{"id": "m1", "meta": {"n_ctx": 4096}}]}

        with mock.patch.object(client, "_get", side_effect=fake_get):
            info = client.engine_info()
        self.assertEqual(info["n_ctx"], 4096)
        self.assertNotIn("kv", info)


class TestFitHaystackTokens(unittest.TestCase):
    def test_trims_to_exact_target(self):
        client = mock.Mock()
        text = "abcdefghij"  # 10 chars, 1 token per char
        client.tokenize_chunks.return_value = list(range(10))
        client.detokenize.return_value = "abcde"
        out = niah.fit_haystack_tokens(client, text, 5)
        self.assertEqual(out, "abcde")
        client.detokenize.assert_called_once_with([0, 1, 2, 3, 4])

    def test_no_trim_when_short_enough(self):
        client = mock.Mock()
        client.tokenize_chunks.return_value = [1, 2, 3]
        out = niah.fit_haystack_tokens(client, "abc", 5)
        self.assertEqual(out, "abc")
        client.detokenize.assert_not_called()


class TestMultiKeyMultiValue(unittest.TestCase):
    def test_multi_key_has_n_fillers_distinct_distractors(self):
        with tempfile.TemporaryDirectory() as tmp:
            recs = _run_generate(tmp)
            self._check_multi_key(recs)

    def _check_multi_key(self, recs):
        mk = [r for r in recs if r["type"] == "multi_key"]
        self.assertTrue(mk)
        for r in mk:
            context = Path(r["context_file"]).read_text()
            facs = niah.FACILITIES_EN if r["lang"] == "en" else niah.FACILITIES_ID
            target_fac = r["slots"]["fac"]
            distractors = set()
            for fac in facs:
                for i in range(niah.SIZES["sanity"][2]):
                    name = f"{fac}-{i:02d}"
                    if name != target_fac and f"the reference number for {name} is" in context \
                       if r["lang"] == "en" else \
                       f"nomor referensi untuk {name} adalah" in context:
                        distractors.add(name)
            self.assertGreaterEqual(len(distractors), niah.SIZES["sanity"][2])
            self.assertEqual(r["answers"], [r["answer"]])

    def test_multi_value_three_codes_same_facility(self):
        with tempfile.TemporaryDirectory() as tmp:
            recs = _run_generate(tmp)
            self._check_multi_value(recs)

    def _check_multi_value(self, recs):
        mv = [r for r in recs if r["type"] == "multi_value"]
        self.assertTrue(mv)
        for r in mv:
            self.assertEqual(len(r["answers"]), 3)
            self.assertEqual(len(set(r["answers"])), 3)
            self.assertEqual(r["answer"], ", ".join(r["answers"]))
            context = Path(r["context_file"]).read_text()
            for code in r["answers"]:
                self.assertIn(code, context)
            # all three records reference the SAME target facility
            fac = r["slots"]["fac"]
            self.assertIn(fac, context)
            # exactly 3 records for the target facility (not 4)
            if r["lang"] == "en":
                pattern = f"the reference number for {fac} is"
            else:
                pattern = f"nomor referensi untuk {fac} adalah"
            self.assertEqual(context.count(pattern), 3,
                             f"Expected exactly 3 occurrences of {pattern!r} in context")


class TestVariableTracking(unittest.TestCase):
    def test_four_hops_in_order_and_answer_matches_v1_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            recs = _run_generate(tmp)
            vt = [r for r in recs if r["type"] == "variable_tracking"]
            self.assertTrue(vt)
            for r in vt:
                context = Path(r["context_file"]).read_text()
                lang = r["lang"]
                chain = ("alpha", "beta", "gamma", "delta") if lang == "en" \
                    else ("alfa", "beta", "gama", "delta")
                tmpl = niah.TEMPLATES[lang]["variable_tracking"]
                code = r["answer"]
                self.assertEqual(r["answers"], [code])
                # answer equals the code assigned to v1 in the first hop
                first = tmpl["first"].format(v1=chain[0], code=code)
                self.assertIn(first, context)
                # all 3 follow hops present, in chain order
                positions = [context.index(first)]
                for dst, src in zip(chain[1:], chain[:-1]):
                    hop = tmpl["follow"].format(dst=dst, src=src)
                    self.assertIn(hop, context)
                    positions.append(context.index(hop))
                self.assertEqual(positions, sorted(positions),
                                 f"hops out of order for {r['id']}")
                # question asks for v4
                self.assertIn(chain[3], r["question"])


class TestEvaluateScoring(unittest.TestCase):
    def _run_eval(self, rec, response_text, kv="int8"):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ctx = tmp / "ctx.txt"
            ctx.write_text("some context")
            rec = {**rec, "context_file": str(ctx)}
            niah_dir = tmp / "niah"
            niah_dir.mkdir()
            (niah_dir / "niah_sanity.jsonl").write_text(json.dumps(rec) + "\n")
            client = mock.Mock()
            client.engine_info.return_value = {"kv": kv}
            client.chat.return_value = {"choices": [{"message": {"content": response_text}}]}
            with mock.patch.object(niah, "RESULTS", tmp), \
                 mock.patch.object(niah, "BasaltClient", return_value=client,
                                   create=True):
                import engine_api as ea
                with mock.patch.object(ea, "BasaltClient", return_value=client):
                    niah.evaluate("sanity", "http://x", "m", 128)
            out = niah_dir / f"niah_eval_sanity_{kv}.jsonl"
            self.assertTrue(out.exists())
            return json.loads(out.read_text().splitlines()[0]), client

    def _evaluate_with(self, rec, response_text, kv="int8"):
        row, _ = self._run_eval(rec, response_text, kv)
        return row

    def test_multi_value_passes_only_with_all_codes(self):
        codes = ["1111-AB22", "3333-CD44", "5555-EF66"]
        rec = {"id": "x", "lang": "en", "type": "multi_value", "depth_target": 0.5,
               "depth_actual": 0.5, "answer": ", ".join(codes), "answers": codes,
               "question": "q"}
        row = self._evaluate_with(rec, f"codes: {codes[0]}, {codes[1]}, {codes[2]}")
        self.assertTrue(row["correct"])
        row = self._evaluate_with(rec, f"codes: {codes[0]}, {codes[1]}")
        self.assertFalse(row["correct"])
        row = self._evaluate_with(rec, f"code: {codes[0]}")
        self.assertFalse(row["correct"])

    def test_output_path_includes_kv(self):
        rec = {"id": "x", "lang": "en", "type": "multi_key", "depth_target": 0.5,
               "depth_actual": 0.5, "answer": "9999-ZZ99", "answers": ["9999-ZZ99"],
               "question": "q"}
        row = self._evaluate_with(rec, "9999-ZZ99", kv="nvfp4")
        self.assertTrue(row["correct"])
        self.assertEqual(row["kv"], "nvfp4")

    def test_chat_called_with_reasoning_effort_none(self):
        rec = {"id": "x", "lang": "en", "type": "multi_key", "depth_target": 0.5,
               "depth_actual": 0.5, "answer": "9999-ZZ99", "answers": ["9999-ZZ99"],
               "question": "q"}
        _, client = self._run_eval(rec, "9999-ZZ99")
        client.chat.assert_called_once()
        _, kwargs = client.chat.call_args
        self.assertEqual(kwargs.get("reasoning_effort"), "none")


class TestConfigs(unittest.TestCase):
    def test_research_configs_max_context(self):
        for name in ("research-int8.json", "research-nvfp4.json"):
            cfg = json.loads((ROOT / "config" / name).read_text())
            self.assertEqual(cfg["models"][0]["max-context"], 160000, name)


if __name__ == "__main__":
    unittest.main()
