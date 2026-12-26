"""Client for a running Basalt server: health, tokenize/detokenize, completions.

The server speaks OpenAI-compatible routes plus llama.cpp-style /tokenize and
/detokenize. Tokenization runs on the server's CPU, so it is safe to use while
the engine serves other requests.
"""
from __future__ import annotations

import json
import urllib.request


class BasaltClient:
    def __init__(self, base: str = "http://localhost:8080",
                 model: str = "qwen4-35b-a3b-iq4_xs", timeout: float = 1800.0):
        self.base = base.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base + path, timeout=15) as r:
            return json.loads(r.read())

    def health(self) -> dict:
        return self._get("/v1/models")

    def engine_info(self) -> dict:
        """The loaded engine's block from /api/monitor (kv format, context, etc.).

        Falls back to the model's "basalt" metadata from /v1/models when
        /api/monitor is unavailable or has no "kv" entry.
        """
        try:
            data = self._get("/api/monitor")
            for v in data.values() if isinstance(data, dict) else []:
                if isinstance(v, dict) and "kv" in v:
                    return v
        except Exception:
            pass
        try:
            data = self._get("/v1/models")
            entries = data.get("data", []) if isinstance(data, dict) else []
            entry = next((e for e in entries
                          if isinstance(e, dict) and e.get("id") == self.model), None)
            if entry is None and entries:
                entry = entries[0]
            if isinstance(entry, dict):
                out = dict(entry.get("basalt") or {})
                out["n_ctx"] = entry.get("meta", {}).get("n_ctx")
                return out
        except Exception:
            pass
        return {}

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text})["tokens"]

    def tokenize_chunks(self, text: str, chunk_chars: int = 200_000) -> list[int]:
        """Tokenize a long text in chunks; boundaries may differ from a single pass (rare)."""
        if len(text) <= chunk_chars:
            return self.tokenize(text)
        ids: list[int] = []
        for i in range(0, len(text), chunk_chars):
            ids.extend(self.tokenize(text[i:i + chunk_chars]))
        return ids

    def detokenize(self, ids: list[int]) -> str:
        out = self._post("/detokenize", {"tokens": ids})
        if isinstance(out, dict):
            return out.get("content", out.get("text", ""))
        return str(out)

    def complete(self, prompt, max_tokens: int = 1, **kw) -> dict:
        payload = {"model": self.model, "prompt": prompt,
                   "max_tokens": max_tokens, "temperature": 0, **kw}
        return self._post("/v1/completions", payload)

    def chat(self, messages: list[dict], max_tokens: int = 64, **kw) -> dict:
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": max_tokens, "temperature": 0, **kw}
        return self._post("/v1/chat/completions", payload)