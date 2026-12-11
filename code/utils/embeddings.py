"""Lightweight semantic-embedding helper for FaithfulRAG sentence alignment.

FaithfulRAG's official "contextual knowledge alignment" stage ranks context
sentences by *semantic* similarity to the self-mined facts (it uses a sentence
encoder). To reproduce that faithfully without a heavy local torch /
sentence-transformers install, we call the DashScope OpenAI-compatible
``/embeddings`` endpoint (``text-embedding-v3``), which is the same provider
already used for the glm-5 / qwen models in this project.

The single public entry point is :func:`embed_texts`. Results are cached in
memory per process so repeated sentences (and repeated runs within a checkpoint)
do not re-pay the API. Credentials are resolved exactly like
environment variables for the DashScope endpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List, Sequence


EMBED_MODEL = os.environ.get("MED_HL_EMBED_MODEL", "text-embedding-v3")
_API_BASE_DEFAULT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_BATCH = 10  # DashScope text-embedding-v3 hard-rejects requests with >10 inputs per call
# text-embedding-v3 rejects over-long inputs (HTTP 400). For similarity scoring the head of a
# passage is representative enough, so truncate each input to a safe character budget
# (~1500 tokens) before sending. Some adversarial chains are one long run-on with no sentence
# boundary, which otherwise reaches the embedder as a single oversized chunk.
_MAX_CHARS = int(os.environ.get("MED_HL_EMBED_MAX_CHARS", "6000"))

# In-process cache: sha1(text) -> embedding vector.
_CACHE: Dict[str, List[float]] = {}


def _credentials() -> tuple[str, str]:
    api_base = os.environ.get("DASHSCOPE_API_BASE", _API_BASE_DEFAULT).strip()
    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY for the embedding endpoint.")
    return api_base.rstrip("/"), api_key


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _post(url: str, payload: dict, api_key: str, retries: int = 4) -> dict:
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                data=data,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=60.0) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError):
            if attempt >= retries - 1:
                raise
            time.sleep(1.0 * (2 ** attempt))
    raise RuntimeError("embedding request failed without a response")


def embed_texts(texts: Sequence[str]) -> List[List[float]]:
    """Return one embedding vector per input text (order preserved, cached)."""
    cleaned = [((text or " ").strip() or " ")[:_MAX_CHARS] for text in texts]
    missing = [text for text in cleaned if _key(text) not in _CACHE]
    if missing:
        api_base, api_key = _credentials()
        url = f"{api_base}/embeddings"
        unique = list(dict.fromkeys(missing))
        for start in range(0, len(unique), _BATCH):
            batch = unique[start : start + _BATCH]
            body = _post(url, {"model": EMBED_MODEL, "input": batch}, api_key)
            vectors = [row["embedding"] for row in body.get("data", [])]
            if len(vectors) != len(batch):
                raise RuntimeError(f"embedding count mismatch: got {len(vectors)} for {len(batch)} inputs")
            for text, vector in zip(batch, vectors):
                _CACHE[_key(text)] = [float(value) for value in vector]
    return [_CACHE[_key(text)] for text in cleaned]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
