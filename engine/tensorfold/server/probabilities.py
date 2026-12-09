"""Validate probability requests before generation or stream headers and format chat/completion logprobs."""

from __future__ import annotations

import json
from typing import Any

from tensorfold.server.errors import RequestError


def probability_options(body: dict[str, Any], *, supported: bool = False, is_completion: bool = False) -> int | None:
    count = body.get("n")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count != 1):
        raise RequestError("n must be 1; multiple choices are not supported")
    enabled = body.get("logprobs")
    top = body.get("top_logprobs")
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20):
        raise RequestError("top_logprobs must be an integer between 0 and 20, or null")

    top_count: int | None
    if is_completion:
        if enabled is None or enabled is False:
            if top is not None:
                raise RequestError("top_logprobs requires logprobs to be enabled")
            return None
        if enabled is True:
            top_count = int(top or 0)
        elif isinstance(enabled, int) and 0 <= enabled <= 20:
            top_count = max(int(enabled), int(top or 0))
        else:
            raise RequestError("logprobs must be an integer between 0 and 20, a boolean, or null")
    else:
        if enabled is not None and not isinstance(enabled, bool):
            raise RequestError("logprobs must be a boolean or null")
        if top is not None and not enabled:
            raise RequestError("top_logprobs requires logprobs: true")
        if not enabled:
            return None
        top_count = int(top or 0)

    if not supported:
        raise RequestError("logprobs are not supported by this model or backend")
    return top_count


def _unwrap_added_tokenizer(tokenizer: Any) -> Any:
    cur = tokenizer
    for _ in range(4):
        if hasattr(cur, "get_added_tokens_decoder"):
            return cur
        inner = getattr(cur, "backend_tokenizer", None) or getattr(cur, "_tokenizer", None)
        if inner is None or inner is cur:
            break
        cur = inner
    return cur


class TokenBytes:
    """ByteLevel token bytes remain intact when a token contains only part of UTF-8."""

    def __init__(self, tokenizer: Any):
        self.outer = tokenizer
        raw = _unwrap_added_tokenizer(tokenizer)
        decoder_obj = getattr(raw, "decoder", None)
        try:
            decoder = json.loads(decoder_obj.__getstate__()) if decoder_obj is not None else None
        except (AttributeError, TypeError, ValueError):
            decoder = {}
        self.cache: dict[int, dict[str, Any]] = {}
        if decoder is None and hasattr(tokenizer, "decode"):
            # Lightweight non-HF test tokenizers fall back cleanly to single-token decode.
            self._fallback = True
            self.tokenizer = raw
            self.added = {}
            self.decode = {}
            return
        if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
            raise RequestError("logprobs require a ByteLevel tokenizer")
        self._fallback = False
        present = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        chars = list(present)
        missing = [b for b in range(256) if b not in present]
        self.decode = dict(zip(map(chr, chars + list(range(256, 256 + len(missing)))), present + missing))
        self.tokenizer = raw
        self.added = raw.get_added_tokens_decoder()

    def token(self, token_id: int) -> dict[str, Any]:
        token_id = int(token_id)
        if token_id not in self.cache:
            if self._fallback:
                text = self.outer.decode([token_id])
                value = {"token": text, "bytes": list(text.encode("utf-8"))}
            else:
                added = self.added.get(token_id)
                piece = self.tokenizer.id_to_token(token_id)
                if piece is None:
                    value = {"token": "", "bytes": None}
                else:
                    raw = b"".join(bytes([self.decode[c]]) if c in self.decode else c.encode("utf-8") for c in piece)
                    value = {"token": raw.decode("utf-8", errors="replace"),
                             "bytes": None if added is not None and added.special else list(raw)}
            self.cache[token_id] = value
        return self.cache[token_id]

    def format(self, rows: list[dict[str, Any]], ends: Any) -> dict[str, Any]:
        return {"content": [{**self.token(row["id"]), "logprob": row["logprob"],
                             "top_logprobs": [{**self.token(token), "logprob": value}
                                             for token, value in row["top"]]}
                            for row in rows if row["id"] not in ends]}

    def format_completion(self, rows: list[dict[str, Any]], top_count: int) -> dict[str, Any]:
        """Format OpenAI ``/v1/completions`` logprobs matching emitted ``token_ids`` 1-to-1."""

        tokens: list[str] = []
        token_logprobs: list[float] = []
        top_logprobs: list[dict[str, float]] = []
        offsets: list[int] = []
        offset = 0
        for row in rows:
            tok_text = self.token(row["id"])["token"]
            tokens.append(tok_text)
            token_logprobs.append(float(row["logprob"]))
            offsets.append(offset)
            offset += len(tok_text)
            if top_count > 0:
                alts: dict[str, float] = {}
                for alt_id, alt_lp in row["top"]:
                    alts[self.token(alt_id)["token"]] = float(alt_lp)
                top_logprobs.append(alts)
        return {
            "text_offset": offsets,
            "token_logprobs": token_logprobs,
            "tokens": tokens,
            "top_logprobs": top_logprobs if top_count > 0 else None,
        }
