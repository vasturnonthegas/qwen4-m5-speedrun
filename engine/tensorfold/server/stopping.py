"""Request stop strings and stop_token_ids remain active when model EOS stopping is disabled."""

from typing import Any

from tensorfold.server.errors import RequestError
from tensorfold.server.text import hide_tool_calls


def stop_token_options(fields: dict[str, Any]) -> tuple[tuple[int, ...], bool]:
    """Validate and normalize ``stop_token_ids`` and ``include_stop_str_in_output``."""

    raw_ids = fields.get("stop_token_ids")
    if raw_ids is None:
        stop_ids: tuple[int, ...] = ()
    else:
        if not isinstance(raw_ids, (list, tuple)) or any(type(t) is not int or t < 0 for t in raw_ids):
            raise RequestError("stop_token_ids must be a list of non-negative integers or null")
        stop_ids = tuple(dict.fromkeys(int(t) for t in raw_ids))
    include = fields.get("include_stop_str_in_output", False)
    if include is None:
        include = False
    if type(include) is not bool:
        raise RequestError("include_stop_str_in_output must be a boolean")
    return stop_ids, include


def stop_options(fields: dict[str, Any]) -> tuple[bool, tuple[str, ...]]:
    ignore = fields.get("ignore_eos", False)
    if not isinstance(ignore, bool):
        raise RequestError("ignore_eos must be a boolean")
    stop_token_options(fields)
    stops = fields.get("stop")
    if stops is None:
        return ignore, ()
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or any(not isinstance(stop, str) or not stop for stop in stops):
        raise RequestError("stop must be a nonempty string, a list of nonempty strings, or null")
    return ignore, tuple(stops)


class StopPolicy:
    def __init__(self, fields: dict[str, Any], tokenizer: Any, lock: Any, eos_ids: frozenset[int]) -> None:
        self.ignore_eos, self.strings = stop_options(fields)
        raw_ids, self.include_stop_str = stop_token_options(fields)
        self.stop_token_ids = frozenset(raw_ids)
        self.model_eos_ids = frozenset() if self.ignore_eos else eos_ids
        self.eos_ids = self.model_eos_ids | self.stop_token_ids
        self.tokenizer, self.lock = tokenizer, lock
        self.tail = max((len(stop) for stop in self.strings), default=0) + 8

    def __call__(self, tokens: list[int]) -> bool:
        if not self.strings:
            return False
        # checked after every token, so a new match ends in the newest tokens: decode only that tail
        with self.lock:
            text = self.tokenizer.decode(tokens[-self.tail:])
        return any(stop in text for stop in self.strings)

    def matched_string(self, text: str) -> tuple[int, str] | None:
        """Earliest (index, stop_string) matched in ``text``, or None."""

        best: tuple[int, str] | None = None
        for stop in self.strings:
            at = text.find(stop)
            if at >= 0 and (best is None or at < best[0]):
                best = (at, stop)
        return best

    def visible(self, text: str, *, partial: bool = False) -> str:
        if not self.strings:
            return text
        hit = self.matched_string(text)
        if hit is not None:
            at, stop = hit
            return text[: at + len(stop)] if self.include_stop_str else text[:at]
        if partial and not self.include_stop_str:
            held = max((size for stop in self.strings for size in range(1, min(len(stop), len(text) + 1))
                        if text.endswith(stop[:size])), default=0)
            return text[:len(text) - held]
        return text

    def flush(self, callback: Any, content: str, reasoning: str | None, sent: str, thought: str, tools: bool) -> None:
        """Stream what the final reply adds to what streamed: text held back as a possible stop string or tag."""

        if callback is None:
            return
        if reasoning and reasoning.startswith(thought) and len(reasoning) > len(thought):
            callback({"reasoning_content": reasoning[len(thought):]})
        shown = hide_tool_calls(content, finished=True) if tools else content
        if shown.startswith(sent) and len(shown) > len(sent):
            callback(shown[len(sent):])
