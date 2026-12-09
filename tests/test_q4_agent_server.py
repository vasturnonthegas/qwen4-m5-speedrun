"""CPU unit and HTTP integration tests for Qwen4 Agent Server, 2048-grid prefix cache, Anthropic shim, and tb256 parity."""

from __future__ import annotations

import http.client
import json
import math
import shutil
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

# Keep CPU unit tests completely off the 48 GiB GPU while sibling GPU tracks benchmark.
mx.set_default_device(mx.cpu)

# Ensure local worktree engine is importable
WORKTREE = Path(__file__).resolve().parents[1]
if str(WORKTREE / "engine") not in sys.path:
    sys.path.insert(0, str(WORKTREE / "engine"))

from tensorfold.engine.prefill_plan import PrefillPlan
from tensorfold.engine.prefix_snapshots import load_snapshot, save_snapshot
from tensorfold.engine.probabilities import Probabilities, capture_mlx
from tensorfold.families import qwen4_exp
from tensorfold.families.qwen4_exp.model_layers import AttentionCache, LinearCache
from tensorfold.families.qwen4_exp.mtp_cache import MTPCache
from tensorfold.server import anthropic
from tensorfold.server.app import ChatApp
from tensorfold.server.checkpoints import CheckpointStore, choose_checkpoints
from tensorfold.server.errors import RequestError
from tensorfold.server.http import Server, make_handler
from tensorfold.server.probabilities import TokenBytes, probability_options
from tensorfold.server.stopping import StopPolicy, stop_options


class FakeQwen4Tokenizer:
    """Deterministic Qwen4-like tokenizer with ByteLevel-compatible piece decoding and special tokens."""

    SPECIALS = {
        "<|endoftext|>": 248044,
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<tool_response>": 248066,
        "</tool_response>": 248067,
        "<think>": 248068,
        "</think>": 248069,
    }

    def __init__(self) -> None:
        self.vocab_size = 248320
        self.eos_token_id = 248046
        self.eos_token_ids = [248046, 248044]
        self.unk_token_id = None
        self.chat_template = "{% if enable_thinking %}<think>{% endif %}low medium high xhigh"
        self._id_to_text: dict[int, str] = {v: k for k, v in self.SPECIALS.items()}
        self._text_to_id: dict[str, int] = dict(self.SPECIALS)
        for b in range(256):
            ch = chr(b)
            self._id_to_text[b + 10] = ch
            self._text_to_id[ch] = b + 10
        # Multi-char helpers for clean roundtrips in tool-call & think tests
        self._extra_words = {
            "assistant": 77091,
            "user": 882,
            "system": 8948,
            "<function=": 1000,
            "read": 1001,
            ">\n": 1002,
            "<parameter=": 1003,
            "path": 1004,
            "foo.py": 1005,
            "</parameter>\n": 1006,
            "</function>\n": 1007,
            "Plan.": 1008,
            " Reasoning done.": 1009,
            " Answer": 1010,
            " ok": 1011,
        }
        for txt, tid in self._extra_words.items():
            self._id_to_text[tid] = txt
            self._text_to_id[txt] = tid

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._text_to_id.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        # Sort longest multi-char tokens first so special markers encode cleanly
        keys = sorted([k for k in self._text_to_id if len(k) > 1], key=len, reverse=True)
        while i < len(text):
            matched = None
            for k in keys:
                if text.startswith(k, i):
                    matched = k
                    break
            if matched is not None:
                out.append(self._text_to_id[matched])
                i += len(matched)
            else:
                out.append(10 + (ord(text[i]) & 0xFF))
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = []
        special_vals = set(self.SPECIALS.values())
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and tid in special_vals and tid in (248044, 248045, 248046):
                continue
            parts.append(self._id_to_text.get(tid, f"t{tid % 97}"))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = False,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        **_: Any,
    ) -> list[int] | str:
        chunks: list[str] = []
        if tools:
            chunks.append("<|im_start|>system\nTools:" + json.dumps(tools, sort_keys=True) + "<|im_end|>\n")
        for m in messages:
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    p = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
                    content += f"<tool_call>\n<function={fn['name']}>\n{p}</function>\n</tool_call>"
            chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
            if enable_thinking:
                chunks.append("<think>\n")
        text = "".join(chunks)
        return self.encode(text) if tokenize else text


class DeterministicFakeQwen4Model:
    """Minimal lane_family model that deterministically predicts logits dependent on accumulated prefix cache offset."""

    lane_family = True
    gpu_tokens = False
    exact_width = 4
    fused_rows = 4
    drafts = 0
    mtp = None

    def __init__(self, tok: FakeQwen4Tokenizer, script_fn: Any) -> None:
        self.args = types.SimpleNamespace(
            vocab_size=tok.vocab_size,
            indexer_compress_ratio=4,
            hidden_size=16,
            num_hidden_layers=2,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            num_attention_heads=2,
        )
        self.tok = tok
        self.script_fn = script_fn

    def make_cache(self) -> list[Any]:
        lc = LinearCache()
        lc.ssm = mx.zeros((1, 2, 4, 4), dtype=mx.float32)
        lc.conv = mx.zeros((1, 3, 8), dtype=mx.bfloat16)
        ac = AttentionCache()
        return [lc, ac]

    def hidden(self, inputs: Any, cache: list[Any]) -> mx.array:
        arr = np.asarray(inputs, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None]
        length = int(arr.shape[1])
        lc, ac = cache[0], cache[1]
        past = int(lc.offset)
        last_tok = int(arr[0, -1])
        # Update LinearCache identically across chunked vs cached prefill
        tok_sum = int(np.sum(arr[0]))
        lc.ssm = lc.ssm + (tok_sum % 17) * 0.001
        lc.conv = mx.full((1, 3, 8), float((past + length) % 13), dtype=mx.bfloat16)
        lc.offset += length
        # Populate AttentionCache with real MLX arrays on step=256 boundary to exercise drop_spare + snapshots
        k = mx.ones((1, 1, length, 4), dtype=mx.bfloat16) * float((past % 7) + 1)
        v = mx.ones((1, 1, length, 4), dtype=mx.bfloat16) * float((last_tok % 5) + 1)
        ik = mx.ones((1, length, 4), dtype=mx.bfloat16)
        ac.update(k, v, ik)
        # Return [1, length, 4] state encoding total sequence offset + ssm checksum + last_tok
        checksum = int(round(float(mx.sum(lc.ssm).item()) * 1000)) % 997
        out = np.zeros((1, length, 4), dtype=np.float32)
        for i in range(length):
            out[0, i, 0] = float(past + i + 1)
            out[0, i, 1] = float(arr[0, i])
            out[0, i, 2] = float(checksum)
            out[0, i, 3] = 1.0 if length > 1 else 0.0
        return mx.array(out)

    def head(self, hidden: mx.array) -> mx.array:
        rows = int(hidden.shape[1])
        vocab = self.args.vocab_size
        base = np.full((1, rows, vocab), -10.0, dtype=np.float32)
        h_np = np.asarray(hidden)
        for r in range(rows):
            pos = int(round(h_np[0, r, 0]))
            last_tok = int(round(h_np[0, r, 1]))
            checksum = int(round(h_np[0, r, 2]))
            next_tok = int(self.script_fn(pos, last_tok, checksum))
            base[0, r, next_tok] = 4.0
            base[0, r, (next_tok + 1) % 500] = 1.5
        return mx.array(base)

    def keep_rows(self, cache: list[Any], rows: int, keep: int) -> None:
        drop = rows - keep
        cache[0].offset -= drop
        cache[1].trim(drop)


class TestQ4AgentServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="q4-unit-"))
        self.tok = FakeQwen4Tokenizer()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_app(self, script_fn: Any, *, enable_thinking: bool = False, snapshot_dir: Path | None = None,
                  spill_bytes: int = 0) -> ChatApp:
        from tensorfold.engine.lane_engine import LaneEngine

        plan = PrefillPlan(2048, (248045,), 256, (248045, 77091, 198))
        model = DeterministicFakeQwen4Model(self.tok, script_fn)
        return ChatApp(
            model,
            self.tok,
            served_name="qwen4",
            model_aliases=["qwen4-test", "claude-sonnet-4-6"],
            engine_factory=lambda m, **kw: LaneEngine(m, prefill_plan=plan, **kw),
            lanes=1,
            max_rows=4,
            max_draft=3,
            enable_thinking=enable_thinking,
            snapshot_dir=snapshot_dir,
            spill_bytes=spill_bytes,
            model_id="qwen4-test|unit",
            use_proposer=False,
            decode_share=0.25,
        )

    def test_qwen4_defaults_to_2048_grid(self) -> None:
        settings = qwen4_exp.engine_settings(types.SimpleNamespace(exact_width=8))
        self.assertEqual(settings["prefill_steps"], (2048, 1024))

    def test_choose_checkpoints_includes_2048_grid_for_raw_prompts(self) -> None:
        prompt = list(range(100, 4600))
        pts = choose_checkpoints(history_len=0, cached=0, last_prompt=None, prompt=prompt, chunk_starts=[2048, 4096])
        self.assertEqual(pts, [2048, 4096])
        pts_resumed = choose_checkpoints(history_len=0, cached=2048, last_prompt=prompt[:4500], prompt=prompt,
                                         chunk_starts=[2048, 4096])
        self.assertEqual(pts_resumed, [4096])

    def test_snapshot_roundtrip_linear_attention_and_mtp_caches(self) -> None:
        lc = LinearCache()
        lc.ssm = mx.ones((1, 2, 4, 4), dtype=mx.float32) * 3.5
        lc.conv = mx.ones((1, 3, 8), dtype=mx.bfloat16) * 2.0
        lc.ple_conv = mx.ones((1, 6, 16), dtype=mx.bfloat16)
        lc.history = mx.array([[11, 22]], dtype=mx.uint32)
        lc.offset = 2100

        ac = AttentionCache()
        k = mx.ones((1, 1, 2100, 4), dtype=mx.bfloat16)
        v = mx.ones((1, 1, 2100, 4), dtype=mx.bfloat16) * 2.0
        ik = mx.ones((1, 2100, 4), dtype=mx.bfloat16) * 3.0
        ac.update(k, v, ik)
        ac.append_pooled(mx.ones((1, 525, 4), dtype=mx.bfloat16))
        self.assertIsNotNone(ac._pooled_buf)

        mtp = MTPCache()
        mtp.update(k[:, :, :2048], v[:, :, :2048], ik[:, :2048])
        mtp.chaining = True
        mtp.update(k[:, :, :3], v[:, :, :3], ik[:, :3])
        mtp.drafted = 3
        mtp.chaining = False

        # drop_spare on clone drops _pooled_buf, trims excess capacity, and trims uncommitted drafted rows
        cloned = self._copy_and_drop([lc, ac, mtp])
        self.assertIsNone(cloned[1]._pooled_buf)
        self.assertEqual(int(cloned[1].keys.shape[2]), 2100)
        self.assertEqual(int(cloned[2].offset), 2048)
        self.assertIsNone(cloned[2].side)

        tokens = list(range(500, 2600))
        path = save_snapshot(self.tmpdir, "unit-model", tokens, cloned)
        self.assertIsNotNone(path)
        loaded = load_snapshot(path, "unit-model")
        self.assertIsNotNone(loaded)
        loaded_tokens, loaded_cache = loaded
        self.assertEqual(loaded_tokens, tokens)
        self.assertEqual(int(loaded_cache[0].offset), 2100)
        self.assertEqual(int(loaded_cache[1].offset), 2100)
        self.assertEqual(int(loaded_cache[2].offset), 2048)
        self.assertTrue(bool(mx.array_equal(loaded_cache[0].ssm, lc.ssm).item()))

    @staticmethod
    def _copy_and_drop(cache: list[Any]) -> list[Any]:
        from tensorfold.engine.family_common import drop_spares
        from tensorfold.engine.lane_engine import LaneEngine

        return drop_spares(LaneEngine.copy_single_cache(cache))

    def test_stop_policy_and_probability_options_validation(self) -> None:
        ignore, strs = stop_options({"ignore_eos": True, "stop_token_ids": [248069, 248046], "stop": "</tool_call>"})
        self.assertTrue(ignore)
        self.assertEqual(strs, ("</tool_call>",))
        pol = StopPolicy({"ignore_eos": True, "stop_token_ids": [248069], "stop": "STOP",
                          "include_stop_str_in_output": False}, self.tok, threading.Lock(), frozenset({248046}))
        self.assertEqual(pol.eos_ids, frozenset({248069}))
        self.assertEqual(pol.visible("abcSTOPdef"), "abc")

        pol_inc = StopPolicy({"stop": "STOP", "include_stop_str_in_output": True},
                             self.tok, threading.Lock(), frozenset({248046}))
        self.assertEqual(pol_inc.visible("abcSTOPdef"), "abcSTOP")

        with self.assertRaises(RequestError):
            stop_options({"stop_token_ids": [-1]})
        with self.assertRaises(RequestError):
            stop_options({"include_stop_str_in_output": "yes"})

        self.assertIsNone(probability_options({"logprobs": False}, supported=True, is_completion=True))
        self.assertEqual(probability_options({"logprobs": 1}, supported=True, is_completion=True), 1)
        self.assertEqual(probability_options({"logprobs": 0}, supported=True, is_completion=True), 0)
        with self.assertRaises(RequestError):
            probability_options({"logprobs": 1}, supported=True, is_completion=False)

    def test_capture_mlx_exact_logprobs_and_tb256_http_server(self) -> None:
        # Step 1: verify raw capture_mlx math against explicit numpy log-softmax
        logits_np = np.array([[1.0, 2.0, -1.0, 4.0, 0.5]], dtype=np.float32)
        probs = Probabilities(top=2, start=10, count=2)
        capture_mlx(mx.array(logits_np), [3], [10], probs)
        rows = probs.emitted([3])
        expected_lse = float(math.log(np.sum(np.exp(logits_np[0]))))
        self.assertAlmostEqual(rows[0]["logprob"], 4.0 - expected_lse, places=5)
        self.assertEqual([t for t, _ in rows[0]["top"]], [3, 1])

        # Step 2: launch HTTP server with fake app that runs Phase 1 (258 tok -> think rollback) then Phase 2 (cache hit)
        def script_fn(pos: int, last_tok: int, _cs: int) -> int:
            # Phase 1: emit 258 tokens ending in sentence periods inside <think>, then after 248069 emit Answer + EOS
            if last_tok == 248069:
                return 1010  # " Answer"
            if last_tok == 1010:
                return 1011  # " ok"
            if last_tok == 1011:
                return 248046  # <|im_end|>
            # In thinking phase, put period token "Plan." (1008) every 5 tokens so sentence rollback lands cleanly
            return 1008 if (pos % 5 == 0) else 1009

        snap_dir = self.tmpdir / "snapshots"
        app = self._make_app(script_fn, enable_thinking=True, snapshot_dir=snap_dir, spill_bytes=1024**2)
        server = Server(("127.0.0.1", 0), make_handler(app))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def post_json(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                conn.close()
                return resp.status, data

            # Build > 2200 token prompt crossing 2048-token grid + assistant <think> tail
            prompt_ids = [200 + (i % 50) for i in range(2200)] + [248045, 77091, 198, 248068, 198]
            st1, r1 = post_json(
                "/v1/completions",
                {
                    "model": "qwen4",
                    "prompt": prompt_ids,
                    "max_tokens": 258,
                    "temperature": 0.0,
                    "stop_token_ids": [248046, 248044],
                    "return_token_ids": True,
                    "logprobs": 1,
                },
            )
            self.assertEqual(st1, 200)
            c1 = r1["choices"][0]
            self.assertEqual(c1["finish_reason"], "length")
            self.assertEqual(len(c1["token_ids"]), 258)
            self.assertEqual(len(c1["logprobs"]["token_logprobs"]), 258)
            self.assertEqual(r1["tensorfold"]["token_ids"], c1["token_ids"])

            # Simulate tb256 rollback to last token ending with "." (token 1008 = "Plan.")
            kept_end = 0
            for idx in range(len(c1["token_ids"]) - 1, 23, -1):
                if c1["logprobs"]["tokens"][idx].endswith((".", "!", "?", "\n")):
                    kept_end = idx + 1
                    break
            self.assertGreaterEqual(kept_end, 24)
            p1_kept = c1["token_ids"][:kept_end]
            p2_prompt = prompt_ids + p1_kept + [248069]

            # Phase 2 hits 2048-token grid checkpoint stored during Phase 1!
            st2, r2 = post_json(
                "/v1/completions",
                {
                    "model": "qwen4",
                    "prompt_token_ids": p2_prompt,
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "stop_token_ids": [248046, 248044],
                    "return_token_ids": True,
                    "logprobs": 1,
                },
            )
            self.assertEqual(st2, 200)
            self.assertGreaterEqual(r2["usage"]["prompt_tokens_details"]["cached_tokens"], 2048)
            c2 = r2["choices"][0]
            self.assertEqual(c2["finish_reason"], "stop")
            self.assertEqual(c2["stop_reason"], 248046)
            self.assertEqual(c2["token_ids"], [1010, 1011, 248046])
            self.assertEqual(len(c2["logprobs"]["token_logprobs"]), 3)

            # Verify stop_token_ids overrides ignore_eos=True immediately mid-stream
            st3, r3 = post_json(
                "/v1/completions",
                {
                    "model": "qwen4",
                    "prompt": prompt_ids,
                    "max_tokens": 20,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "stop_token_ids": [1008],
                    "return_token_ids": True,
                },
            )
            self.assertEqual(st3, 200)
            self.assertEqual(r3["choices"][0]["stop_reason"], 1008)
            self.assertEqual(r3["choices"][0]["token_ids"][-1], 1008)

            # Verify Ollama /api/tags, /api/ps, /api/show, /api/chat (model-router / lo integration)
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/ps")
            ps_data = json.loads(conn.getresponse().read().decode("utf-8"))
            conn.close()
            self.assertIn("qwen4", [m["name"] for m in ps_data["models"]])

            st_oc, oc_data = post_json(
                "/api/chat",
                {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": False,
                 "think": False, "options": {"num_predict": 4, "temperature": 0.0}},
            )
            self.assertEqual(st_oc, 200)
            self.assertTrue(oc_data["done"])
            self.assertGreaterEqual(oc_data["eval_count"], 1)
        finally:
            server.shutdown()
            server.server_close()
            app.close()

    def test_anthropic_messages_streaming_tools_and_count_tokens(self) -> None:
        # Script outputs <think>Plan.</think>\n<tool_call>\n<function=read>\n<parameter=path>\nfoo.py\n</parameter>\n</function>\n</tool_call><|im_end|>
        sequence = [
            1008,       # Plan. (inside <think>)
            248069,     # </think>
            10 + ord("\n"),
            248058,     # <tool_call>
            10 + ord("\n"),
            1000,       # <function=
            1001,       # read
            1002,       # >\n
            1003,       # <parameter=
            1004,       # path
            1002,       # >\n
            1005,       # foo.py
            10 + ord("\n"),
            1006,       # </parameter>\n
            1007,       # </function>\n
            248059,     # </tool_call>
            248046,     # <|im_end|>
        ]
        step_counter = {"idx": 0}

        def script_fn(pos: int, last_tok: int, _cs: int) -> int:
            i = step_counter["idx"]
            step_counter["idx"] += 1
            if i < len(sequence):
                return sequence[i]
            # Turn 2 followup response
            offset = i - len(sequence)
            followup_tokens = [1010, 1011, 248046]
            return followup_tokens[offset] if offset < len(followup_tokens) else 248046

        app = self._make_app(script_fn, enable_thinking=True)
        server = Server(("127.0.0.1", 0), make_handler(app))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tools = [{
                "name": "read",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
                "cache_control": {"type": "ephemeral"},
            }]
            req_body = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 128,
                "system": [{"type": "text", "text": "You are concise.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Read foo.py"}]}],
                "tools": tools,
                "tool_choice": {"type": "auto"},
                "thinking": {"type": "enabled", "budget_tokens": 64},
                "stream": True,
            }

            # 1. count_tokens endpoint
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages/count_tokens", body=json.dumps(req_body),
                         headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            ct_resp = json.loads(conn.getresponse().read().decode("utf-8"))
            conn.close()
            self.assertGreater(ct_resp["input_tokens"], 10)

            # 2. Streaming /v1/messages with thinking + tool_use
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages", body=json.dumps(req_body),
                         headers={"Content-Type": "application/json", "x-api-key": "test"})
            raw_sse = conn.getresponse().read().decode("utf-8")
            conn.close()
            events: list[tuple[str, dict[str, Any]]] = []
            cur_ev = ""
            for line in raw_sse.splitlines():
                if line.startswith("event: "):
                    cur_ev = line[7:].strip()
                elif line.startswith("data: "):
                    events.append((cur_ev, json.loads(line[6:])))

            ev_names = [name for name, _ in events]
            self.assertEqual(ev_names[0], "message_start")
            self.assertIn("content_block_start", ev_names)
            self.assertEqual(ev_names[-2], "message_delta")
            self.assertEqual(ev_names[-1], "message_stop")

            # Verify thinking delta, signature_delta, tool_use block, and partial_json reconstruct {"path":"foo.py"}
            block_starts = [p["content_block"] for n, p in events if n == "content_block_start"]
            self.assertEqual(block_starts[0]["type"], "thinking")
            self.assertTrue(any(b["type"] == "tool_use" and b["name"] == "read" for b in block_starts))
            json_parts = [
                p["delta"]["partial_json"]
                for n, p in events
                if n == "content_block_delta" and p["delta"].get("type") == "input_json_delta"
            ]
            self.assertEqual(json.loads("".join(json_parts)), {"path": "foo.py"})
            msg_delta = [p for n, p in events if n == "message_delta"][-1]
            self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")
            tool_id = next(b["id"] for b in block_starts if b["type"] == "tool_use")

            # 3. Non-streaming follow-up turn with assistant tool_use + user tool_result
            followup = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 32,
                "system": req_body["system"],
                "tools": tools,
                "thinking": {"type": "disabled"},
                "messages": [
                    {"role": "user", "content": "Read foo.py"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": "Plan.", "signature": "tensorfold"},
                            {"type": "tool_use", "id": tool_id, "name": "read", "input": {"path": "foo.py"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "print(1)"}],
                    },
                ],
                "stream": False,
            }
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/messages", body=json.dumps(followup),
                         headers={"Content-Type": "application/json"})
            r2 = json.loads(conn.getresponse().read().decode("utf-8"))
            conn.close()
            self.assertEqual(r2["type"], "message")
            self.assertEqual(r2["stop_reason"], "end_turn")
            self.assertEqual(r2["content"][-1]["type"], "text")
            self.assertIn("Answer", r2["content"][-1]["text"])
        finally:
            server.shutdown()
            server.server_close()
            app.close()

    def test_persistent_disk_snapshot_reload_and_anthropic_cache_usage_accounting(self) -> None:
        snap_dir = self.tmpdir / "persist-snaps"

        def script_fn(pos: int, last_tok: int, checksum: int) -> int:
            return 248046 if (pos % 11 == 0) else 1010

        prompt_ids = [200 + (i % 70) for i in range(2300)]

        # 1. Cold run with explicit cache_prefix_len=2048 (pins and writes snapshot to snap_dir)
        app1 = self._make_app(script_fn, enable_thinking=False, snapshot_dir=snap_dir, spill_bytes=4 * 1024**2)
        s1 = Server(("127.0.0.1", 0), make_handler(app1))
        p1 = s1.server_address[1]
        t1 = threading.Thread(target=s1.serve_forever, daemon=True)
        t1.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", p1, timeout=10)
            conn.request("POST", "/v1/completions",
                         body=json.dumps({
                             "model": "qwen4", "prompt": prompt_ids, "max_tokens": 8,
                             "temperature": 0.0, "cache_prefix_len": 2048, "return_token_ids": True,
                         }),
                         headers={"Content-Type": "application/json"})
            cold = json.loads(conn.getresponse().read().decode("utf-8"))
            conn.close()
            self.assertEqual(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            cold_sha = cold["tensorfold"]["token_sha"]
            self.assertTrue(any(snap_dir.glob("*.safetensors")))
        finally:
            s1.shutdown()
            s1.server_close()
            app1.close()

        # 2. Fresh server instance reloads snapshot from disk and achieves 100% bit-exact parity + cached hit
        app2 = self._make_app(script_fn, enable_thinking=False, snapshot_dir=snap_dir, spill_bytes=4 * 1024**2)
        s2 = Server(("127.0.0.1", 0), make_handler(app2))
        p2 = s2.server_address[1]
        t2 = threading.Thread(target=s2.serve_forever, daemon=True)
        t2.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", p2, timeout=10)
            conn.request("POST", "/v1/completions",
                         body=json.dumps({
                             "model": "qwen4", "prompt": prompt_ids, "max_tokens": 8,
                             "temperature": 0.0, "return_token_ids": True,
                         }),
                         headers={"Content-Type": "application/json"})
            warm = json.loads(conn.getresponse().read().decode("utf-8"))
            conn.close()
            self.assertEqual(warm["usage"]["prompt_tokens_details"]["cached_tokens"], 2048)
            self.assertEqual(warm["tensorfold"]["token_sha"], cold_sha)

            # 3. Verify Anthropic /v1/messages splits uncached input_tokens and cache_read_input_tokens cleanly
            long_sys = " ".join(f"rule{i}" for i in range(600))
            msg_req = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 8,
                "system": long_sys,
                "messages": [{"role": "user", "content": "check"}],
                "thinking": {"type": "disabled"},
                "stream": False,
            }
            for call_idx in range(2):
                conn = http.client.HTTPConnection("127.0.0.1", p2, timeout=10)
                conn.request("POST", "/v1/messages", body=json.dumps(msg_req),
                             headers={"Content-Type": "application/json"})
                ans = json.loads(conn.getresponse().read().decode("utf-8"))
                conn.close()
                u = ans["usage"]
                if call_idx == 1:
                    self.assertGreater(u["cache_read_input_tokens"], 0)
                    self.assertGreater(u["input_tokens"], 0)
        finally:
            s2.shutdown()
            s2.server_close()
            app2.close()


if __name__ == "__main__":
    unittest.main()
