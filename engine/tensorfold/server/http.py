"""OpenAI, Anthropic, and Ollama-compatible HTTP server with fast SSE streaming, raw token-IDs, and logprobs."""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from tensorfold.engine import grammar
from tensorfold.server import anthropic, metrics, responses
from tensorfold.server.tools import (active_tool_specs, parse_tool_calls_from_content, stream_tool_call_deltas,
                                     tool_choice_requires_call)
from tensorfold.server.decisions import DecisionError
from tensorfold.server.errors import CapacityError, RequestError, error_body
from tensorfold.server.request_options import parse_numbers, thinking_fields
from tensorfold.server.probabilities import TokenBytes, probability_options
from tensorfold.server.messages import normalize_messages, validate_modalities
from tensorfold.server.tool_policy import ToolCallPolicy
from tensorfold.server.cancellation import RequestCancelled, socket_cancellation
from tensorfold.server.stacks import Rearming

# TENSORFOLD_REQUEST_LOG=path appends every request body (one JSON a line), for exact replays of real traffic
_REQUEST_LOG = os.environ.get("TENSORFOLD_REQUEST_LOG", "")


def _memory(reset_peak: bool, *, admission: Any = None) -> dict[str, int]:
    """MLX's memory in bytes: live buffers, its cache of freed ones, and the peak (since the last reset)."""

    if admission is not None:
        return admission.memory_snapshot(reset_peak)
    try:
        import mlx.core as mx
    except ImportError:          # the CUDA server
        return {}
    memory = {"active": int(mx.get_active_memory()), "cache": int(mx.get_cache_memory()),
              "peak": int(mx.get_peak_memory())}
    if reset_peak:
        mx.reset_peak_memory()
    return memory


class Server(ThreadingHTTPServer):
    """One thread a connection; the listen backlog takes a burst of clients connecting at once."""

    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def _token_bytes(app: Any) -> TokenBytes:
    tb = getattr(app, "_probability_decoder", None)
    if tb is None:
        lock = getattr(app, "tokenizer_lock", None) or nullcontext()
        with lock:
            tb = TokenBytes(app.tokenizer)
        app._probability_decoder = tb
    return tb


def redact_images(value: Any) -> Any:
    """A request body for the request log: every image part's URL or data replaced, the rest kept."""

    if isinstance(value, list):
        return [redact_images(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "image_url":
        return {**value, "image_url": {"url": "<redacted>"}}
    return {key: redact_images(item) for key, item in value.items()}


def reply_model(app: Any, body: Any) -> str:
    """The id a reply names: the one the request asked for when this endpoint answers to it, else the served name."""

    asked = body.get("model") if isinstance(body, dict) else None
    name = str(getattr(app, "served_name", "") or getattr(app, "served", "") or "")
    return asked if isinstance(asked, str) and asked in (getattr(app, "model_ids", None) or [name]) else name


def served_model_ids(served_name: str, aliases: list[str] | None = None) -> list[str]:
    """Return the OpenAI model ids this endpoint advertises."""

    ids: list[str] = []
    for value in [served_name, *(aliases or [])]:
        model_id = str(value or "").strip()
        if model_id and model_id not in ids:
            ids.append(model_id)
    return ids


def make_handler(app: Any) -> type[BaseHTTPRequestHandler]:
    class Handler(Rearming):              # USR1's stack dump armed again after each request
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[tensorfold] {self.address_string()} {format % args}")

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:                    # so a pooling client does not reuse the socket
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _discard_body(self) -> None:
            """Read a refused request's body, so it cannot reach the next request on this connection."""

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if 0 <= length <= 32 * 1024**2:
                self.rfile.read(length)
            else:
                self.close_connection = True

        def _route(self) -> str:
            # Tolerate query strings, trailing slashes and client URLs with or without the /v1 prefix.
            return self.path.split("?", 1)[0].rstrip("/")

        def do_GET(self) -> None:
            route = self._route()
            if responses.route(route):
                return responses.get(self, app, responses.route(route))
            if route in {"/metrics", "/v1/metrics"}:
                return metrics.send(self, app)
            if route in {"/api/tags", "/api/ps"}:
                self._send_json(
                    {
                        "models": [
                            {"name": model_id, "model": model_id}
                            for model_id in app.model_ids
                        ]
                    }
                )
                return
            if route in {"", "/health", "/v1/health"}:
                self._send_json(
                    {
                        "status": "ok",
                        "model": app.served_name,
                        "model_ids": app.model_ids,
                        "max_batch_size": app.max_batch_size,
                        "warming": bool(getattr(app, "warming", False)),
                        "memory": _memory("reset_peak=1" in self.path, admission=getattr(app, "prompt_memory", None)),
                    }
                )
                return
            if route.endswith("/models") or route == "/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "tensorfold",
                            }
                            for model_id in app.model_ids
                        ],
                    }
                )
                return
            self._send_json({"error": {"message": f"unknown path {self.path}"}}, status=404)

        def _legacy_prompt_to_text(self, prompt: Any) -> str:
            if isinstance(prompt, str):
                return prompt
            if isinstance(prompt, list):
                if all(type(token_id) is int for token_id in prompt):
                    lock = getattr(app, "tokenizer_lock", None) or nullcontext()
                    with lock:
                        return app.tokenizer.decode([int(token_id) for token_id in prompt])
                return "\n".join(self._legacy_prompt_to_text(item) for item in prompt)
            if prompt is None:
                return ""
            return str(prompt)

        def _vocab_limit(self) -> int:
            if hasattr(app, "_vocab_size"):
                return int(app._vocab_size())
            lock = getattr(app, "tokenizer_lock", None) or nullcontext()
            with lock:
                tokenizer = getattr(app.tokenizer, "_tokenizer", app.tokenizer)
                try:
                    return int(len(tokenizer))
                except TypeError:
                    return int(getattr(tokenizer, "vocab_size", 0) or 0)

        def _legacy_prompt(self, prompt: Any) -> str | list[int]:
            """A completion's prompt as the model reads it: token ids as given, anything else as text."""

            if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
                vocab = self._vocab_limit()
                if any(type(t) is not int or not 0 <= t < vocab for t in prompt):
                    raise RequestError(f"prompt token ids must be integers in the valid range 0 to {vocab - 1}")
                return list(prompt)
            return self._legacy_prompt_to_text(prompt)

        def do_DELETE(self) -> None:
            responses.delete(self, app, responses.route(self._route()))

        def do_POST(self) -> None:
            route = self._route()
            if route in {"/v1/messages", "/messages"}:
                return anthropic.post_messages(self, app)
            if route in {"/v1/messages/count_tokens", "/messages/count_tokens"}:
                return anthropic.post_count_tokens(self, app)
            if route == "/api/show":
                return self._post_ollama_show(app)
            if route == "/api/chat":
                return self._post_ollama_chat(app)
            if route.endswith("/decisions"):
                return self._post_decisions(app)
            if responses.route(route) == "":         # a Response: this handler's chat completion, translated
                return responses.post(self, app)

            is_chat_completion = route.endswith("/chat/completions")
            is_text_completion = route.endswith("/completions") and not is_chat_completion
            if not is_chat_completion and not is_text_completion:
                self._discard_body()
                self._send_json({"error": {"message": f"unknown path {self.path}"}}, status=404)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 32 * 1024**2:
                    self.close_connection = True         # the unread body must not reach the next request
                    raise RequestError("request body exceeds the 32 MiB limit")
                body = parse_numbers(json.loads(self.rfile.read(length) or b"{}"))
                validate_modalities(body)
                logprobs_top = probability_options(
                    body,
                    supported=bool(getattr(app, "supports_logprobs", False)),
                    is_completion=is_text_completion,
                )
                stream_options = body.get("stream_options")
                if stream_options is not None and not isinstance(stream_options, dict):
                    raise RequestError("stream_options must be an object or null")
                include_usage = True if stream_options is None else stream_options.get("include_usage", True)
                if type(include_usage) is not bool:
                    raise RequestError("stream_options.include_usage must be a boolean")
                named = reply_model(app, body)          # the id the request asked for, as vLLM names it
                if _REQUEST_LOG and body.get("priority") != "background":   # batch jobs are not client traffic
                    with open(_REQUEST_LOG, "a") as handle:
                        handle.write(json.dumps(redact_images(body)) + "\n")
                raw_kw: dict[str, Any] = {}
                if "prompt_token_ids" in body and body["prompt_token_ids"] is not None:
                    raw_ids = body["prompt_token_ids"]
                    if not isinstance(raw_ids, list) or not raw_ids or any(type(t) is not int for t in raw_ids):
                        raise RequestError("prompt_token_ids must be a non-empty list of integers")
                    messages, tools = [], []
                    raw_kw["prompt"] = self._legacy_prompt(raw_ids)
                elif is_chat_completion:
                    messages = normalize_messages(body.get("messages"), allow_images=getattr(app, "vision", None) is not None)
                    tools = active_tool_specs(body.get("tools"), body.get("tool_choice"))
                elif isinstance(body.get("messages"), list) and body["messages"]:
                    messages, tools = normalize_messages(body["messages"], allow_images=getattr(app, "vision", None) is not None), []
                elif getattr(app, "accepts_raw_prompt", False):
                    # a text completion reads its prompt raw, as vLLM and mlx_lm do: no chat template, no think block
                    messages, tools = [], []
                    raw_kw["prompt"] = self._legacy_prompt(body.get("prompt", ""))
                else:
                    messages = [{"role": "user", "content": self._legacy_prompt_to_text(body.get("prompt", ""))}]
                    tools = []
                want_token_ids = (
                    bool(body.get("return_token_ids"))
                    or isinstance(raw_kw.get("prompt"), list)
                    or "prompt_token_ids" in body
                )
                max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
                temperature = float(body.get("temperature") or 0.0)
                # Preserve raw sampling and scheduling options; an absent temperature differs from temperature zero.
                sampling_fields = {k: body[k] for k in ("temperature", "top_p", "top_k", "min_p", "seed", "priority",
                                                        "draft", "thinking_budget", "ignore_eos", "stop",
                                                        "stop_token_ids", "include_stop_str_in_output",
                                                        "return_token_ids", "cache_prefix_len",
                                                        "logprobs", "top_logprobs",
                                                        *grammar.FIELDS)
                                   if k in body}
                if logprobs_top is not None:
                    sampling_fields["logprobs_top"] = logprobs_top
                problem = grammar.refusal(body, app)        # compiled before a stream's headers: a bad grammar is a 400
                if problem:
                    raise RequestError(problem)
                if tools and tool_choice_requires_call(body.get("tool_choice")):
                    sampling_fields["tool_call_required"] = True     # the engine opens the answer with a call
                sampling_fields.update(thinking_fields(body, getattr(app, "effort_levels", frozenset())))
                sampling_kw = ({"sampling": sampling_fields}
                               if getattr(app, "accepts_sampling", False) else {})
                if getattr(app, "accepts_cancellation", False):
                    sampling_kw["cancellation"] = socket_cancellation(self.connection)
                stream = bool(body.get("stream", False))
                tool_policy = ToolCallPolicy(body)
            except RequestError as exc:
                self._send_json({"error": error_body(exc)},
                                status=503 if isinstance(exc, CapacityError) else 400)
                return
            except Exception as exc:
                self._send_json({"error": {"message": str(exc)}}, status=400)
                return

            completion_id = (
                f"chatcmpl-{uuid.uuid4().hex}"
                if is_chat_completion
                else f"cmpl-{uuid.uuid4().hex}"
            )
            created = int(time.time())

            def usage_from_reply(reply: dict[str, Any]) -> dict[str, Any]:
                return {
                    "prompt_tokens": reply["prompt_tokens"],
                    "completion_tokens": reply["completion_tokens"],
                    "total_tokens": reply["prompt_tokens"] + reply["completion_tokens"],
                    "prompt_tokens_details": {"cached_tokens": reply.get("cached_tokens", 0)},
                    "completion_tokens_details": {"reasoning_tokens": reply.get("reasoning_tokens", 0)},
                }

            def format_logprobs(reply: dict[str, Any]) -> Any:
                rows = reply.get("logprobs_rows")
                if rows is None:
                    return None
                tb = _token_bytes(app)
                if is_text_completion:
                    return tb.format_completion(rows, int(logprobs_top or 0))
                return tb.format(rows, set(getattr(app, "stop_ids", ())))

            def response_extras(reply: dict[str, Any]) -> dict[str, Any]:
                extras: dict[str, Any] = {
                    "exact_mode": app.exact_mode.get("mode", "target-verified")
                }
                if reply.get("batch_size"):
                    extras["tensorfold"] = {
                        "batch_size": reply["batch_size"],
                        "seconds": reply["seconds"],
                    }
                if reply.get("runtime"):
                    extras["tensorfold"] = reply["runtime"]
                if reply.get("speculative"):
                    extras["speculative"] = reply["speculative"]
                if reply.get("pass_economics"):
                    extras["pass_economics"] = reply["pass_economics"]
                return extras

            def attach_tool_calls(reply: dict[str, Any]) -> dict[str, Any]:
                return tool_policy.finish(reply, tools, parse_tool_calls_from_content)

            def stream_chunk(
                delta: str | dict[str, Any] = "",
                finish_reason: str | None = None,
            ) -> dict[str, Any]:
                if is_text_completion:
                    return {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": named,
                        "choices": [
                            {
                                "index": 0,
                                "text": delta,
                                "finish_reason": finish_reason,
                                "logprobs": None,
                            }
                        ],
                    }
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": named,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta if isinstance(delta, dict) else ({"content": delta} if delta else {}),
                            "finish_reason": finish_reason,
                        }
                    ],
                }

            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True

                    def emit(payload: dict[str, Any]) -> None:
                        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                    def finish_stream(
                        finish_reason: str | None,
                        *,
                        error: BaseException | None = None,
                        extras: dict[str, Any] | None = None,
                        reply: dict[str, Any] | None = None,
                    ) -> None:
                        if error is not None:
                            payload = {"error": {"message": str(error), "type": "server_error"}}
                        else:
                            payload = stream_chunk("", finish_reason or "length")
                            if reply is not None:
                                ch = payload["choices"][0]
                                if reply.get("stop_reason") is not None or is_text_completion:
                                    ch["stop_reason"] = reply.get("stop_reason")
                                if want_token_ids and "token_ids" in reply:
                                    ch["token_ids"] = reply["token_ids"]
                                formatted_lp = format_logprobs(reply)
                                if formatted_lp is not None:
                                    ch["logprobs"] = formatted_lp
                                if want_token_ids and "prompt_token_ids" in reply:
                                    payload["prompt_token_ids"] = reply["prompt_token_ids"]
                            if extras:
                                payload.update(extras)
                        emit(payload)
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()

                    def on_delta(delta: str | dict[str, Any]) -> None:
                        # Text completions carry content strings only, excluding reasoning deltas as non-streamed replies do.
                        if is_text_completion and not isinstance(delta, str):
                            return
                        emit(stream_chunk(delta))

                    try:
                        if tools:
                            streamed = [False]

                            def on_prose(delta: str | dict[str, Any]) -> None:
                                delta = tool_policy.delta(delta)
                                if not delta:
                                    return
                                if not streamed[0]:
                                    streamed[0] = True
                                    emit(stream_chunk({"role": "assistant"}))
                                emit(stream_chunk(delta))

                            extra = (
                                {"on_delta": on_prose}
                                if getattr(app, "streams_prose_with_tools", False) else {}
                            )
                            reply = attach_tool_calls(
                                app.chat(
                                    messages,
                                    max_tokens=max_tokens,
                                    temperature=temperature,
                                    tools=tools,
                                    **extra,
                                    **sampling_kw,
                                    **raw_kw,
                                )
                            )
                            tail = tool_policy.flush()
                            if tail:
                                if not streamed[0]:
                                    streamed[0] = True
                                    emit(stream_chunk({"role": "assistant"}))
                                emit(stream_chunk(tail))
                            tool_calls = reply.get("tool_calls")
                            if tool_calls and not reply.get("tool_calls_streamed"):
                                # (calls the app already streamed as they were written are not sent twice)
                                emit(stream_chunk({"role": "assistant"}))
                                for delta in stream_tool_call_deltas(tool_calls):
                                    emit(stream_chunk(delta))
                            elif reply.get("content") and not streamed[0]:
                                emit(stream_chunk(str(reply["content"])))
                        else:
                            if is_chat_completion:
                                emit(stream_chunk({"role": "assistant"}))
                            reply = app.chat(
                                messages,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                on_delta=on_delta,
                                **sampling_kw,
                                **raw_kw,
                            )
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except RequestCancelled:
                        return
                    except RequestError as exc:
                        emit({"error": error_body(exc)})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    except Exception as exc:
                        print(
                            f"[tensorfold] stream error: {type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        traceback.print_exc()
                        try:
                            finish_stream(None, error=exc)
                        except BrokenPipeError:
                            pass
                        return
                    extras = response_extras(reply)
                    if include_usage and "prompt_tokens" in reply and "completion_tokens" in reply:
                        # Clients that time the stream count tokens from here.
                        extras["usage"] = usage_from_reply(reply)
                    finish_stream(reply.get("finish_reason") or "length", extras=extras, reply=reply)
                    return

                reply = attach_tool_calls(
                    app.chat(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        tools=tools or None,
                        **sampling_kw,
                        **raw_kw,
                    )
                )
                formatted_lp = format_logprobs(reply)
                if is_text_completion:
                    choice: dict[str, Any] = {
                        "index": 0,
                        "text": reply["content"],
                        "finish_reason": reply["finish_reason"],
                        "stop_reason": reply.get("stop_reason"),
                        "logprobs": formatted_lp,
                    }
                    if want_token_ids and "token_ids" in reply:
                        choice["token_ids"] = reply["token_ids"]
                    payload = {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": named,
                        "choices": [choice],
                        "usage": usage_from_reply(reply),
                        **response_extras(reply),
                    }
                    if want_token_ids and "prompt_token_ids" in reply:
                        payload["prompt_token_ids"] = reply["prompt_token_ids"]
                    self._send_json(payload)
                    return

                message: dict[str, Any] = {
                    "role": "assistant",
                    "content": None if reply.get("tool_calls") else reply["content"],
                }
                if reply.get("reasoning"):
                    message["reasoning_content"] = reply["reasoning"]
                if reply.get("tool_calls"):
                    message["tool_calls"] = reply["tool_calls"]
                chat_choice: dict[str, Any] = {
                    "index": 0,
                    "message": message,
                    "finish_reason": reply["finish_reason"],
                }
                if reply.get("stop_reason") is not None:
                    chat_choice["stop_reason"] = reply["stop_reason"]
                if formatted_lp is not None:
                    chat_choice["logprobs"] = formatted_lp
                if want_token_ids and "token_ids" in reply:
                    chat_choice["token_ids"] = reply["token_ids"]
                chat_payload = {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": named,
                    "choices": [chat_choice],
                    "usage": usage_from_reply(reply),
                    **response_extras(reply),
                }
                if want_token_ids and "prompt_token_ids" in reply:
                    chat_payload["prompt_token_ids"] = reply["prompt_token_ids"]
                self._send_json(chat_payload)
            except (BrokenPipeError, ConnectionResetError, RequestCancelled):
                pass
            except RequestError as exc:
                self._send_json({"error": error_body(exc)}, status=400)
            except Exception as exc:  # surface runner errors to the client
                print(f"[tensorfold] request error: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                try:
                    self._send_json({"error": {"message": str(exc)}}, status=500)
                except Exception:
                    pass

        def _post_ollama_show(self, app: Any) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if 0 <= length <= 32 * 1024**2:
                    self.rfile.read(length)
            except Exception:
                pass
            caps = ["completion", "tools"]
            if bool(getattr(app, "enable_thinking", False)) or bool(getattr(app, "think_markers", None)):
                caps.append("thinking")
            self._send_json({
                "capabilities": caps,
                "details": {"family": "qwen4_exp"},
            })

        def _post_ollama_chat(self, app: Any) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 32 * 1024**2:
                    raise RequestError("request body exceeds the 32 MiB limit")
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise RequestError("request body must be a JSON object")
                options = body.get("options") or {}
                if not isinstance(options, dict):
                    raise RequestError("options must be an object")
                req_fields: dict[str, Any] = {}
                for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                                 ("seed", "seed"), ("stop", "stop"), ("num_predict", "max_tokens")):
                    if src in options and options[src] is not None:
                        req_fields[dst] = options[src]
                if "think" in body and body["think"] is not None:
                    req_fields["chat_template_kwargs"] = {"enable_thinking": bool(body["think"])}
                if body.get("format") == "json":
                    req_fields["response_format"] = {"type": "json_object"}
                parsed = parse_numbers(req_fields)
                messages = normalize_messages(body.get("messages"), allow_images=getattr(app, "vision", None) is not None)
                tools = active_tool_specs(body.get("tools"), None)
                named = reply_model(app, body)
                max_tokens = parsed.get("max_tokens") or getattr(app, "default_max_tokens", 4096)
                temperature = float(parsed.get("temperature") or 0.0)
                parsed.update(thinking_fields(parsed, getattr(app, "effort_levels", frozenset())))
                sampling_kw: dict[str, Any] = {"sampling": parsed} if getattr(app, "accepts_sampling", False) else {}
                if getattr(app, "accepts_cancellation", False):
                    sampling_kw["cancellation"] = socket_cancellation(self.connection)
                stream = bool(body.get("stream", False))
            except RequestError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            if not stream:
                try:
                    reply = ToolCallPolicy({}).finish(
                        app.chat(messages, max_tokens=max_tokens, temperature=temperature, tools=tools or None, **sampling_kw),
                        tools,
                        parse_tool_calls_from_content,
                    )
                except RequestError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                    return
                msg: dict[str, Any] = {"role": "assistant", "content": reply.get("content") or ""}
                if reply.get("reasoning"):
                    msg["thinking"] = reply["reasoning"]
                if reply.get("tool_calls"):
                    msg["tool_calls"] = reply["tool_calls"]
                rt = reply.get("runtime") or {}
                total_ns = int((rt.get("seconds") or reply.get("seconds") or 0.0) * 1e9)
                prefill_ns = int((rt.get("prefill_seconds") or 0.0) * 1e9)
                eval_ns = max(1, total_ns - prefill_ns)
                self._send_json({
                    "model": named,
                    "message": msg,
                    "done": True,
                    "done_reason": "stop" if reply.get("finish_reason") != "length" else "length",
                    "prompt_eval_count": int(reply.get("prompt_tokens", 0)),
                    "eval_count": int(reply.get("completion_tokens", 0)),
                    "total_duration": total_ns,
                    "prompt_eval_duration": prefill_ns,
                    "eval_duration": eval_ns,
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit_ndjson(obj: dict[str, Any]) -> None:
                self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
                self.wfile.flush()

            def on_ollama_delta(delta: str | dict[str, Any]) -> None:
                msg_part: dict[str, Any] = {"role": "assistant", "content": ""}
                if isinstance(delta, str):
                    msg_part["content"] = delta
                elif isinstance(delta, dict):
                    if delta.get("reasoning_content"):
                        msg_part["thinking"] = delta["reasoning_content"]
                    if delta.get("content"):
                        msg_part["content"] = delta["content"]
                    if delta.get("tool_calls"):
                        msg_part["tool_calls"] = delta["tool_calls"]
                emit_ndjson({"model": named, "message": msg_part, "done": False})

            try:
                reply = ToolCallPolicy({}).finish(
                    app.chat(messages, max_tokens=max_tokens, temperature=temperature,
                             tools=tools or None, on_delta=on_ollama_delta, **sampling_kw),
                    tools,
                    parse_tool_calls_from_content,
                )
                rt = reply.get("runtime") or {}
                total_ns = int((rt.get("seconds") or reply.get("seconds") or 0.0) * 1e9)
                prefill_ns = int((rt.get("prefill_seconds") or 0.0) * 1e9)
                eval_ns = max(1, total_ns - prefill_ns)
                emit_ndjson({
                    "model": named,
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop" if reply.get("finish_reason") != "length" else "length",
                    "prompt_eval_count": int(reply.get("prompt_tokens", 0)),
                    "eval_count": int(reply.get("completion_tokens", 0)),
                    "total_duration": total_ns,
                    "prompt_eval_duration": prefill_ns,
                    "eval_duration": eval_ns,
                })
            except (BrokenPipeError, ConnectionResetError, RequestCancelled):
                return
            except Exception as exc:
                emit_ndjson({"error": str(exc), "done": True})

        def _post_decisions(self, app: Any) -> None:
            decide = getattr(app, "decisions", None)
            if decide is None:
                self._send_json({"error": {"message": f"unknown path {self.path}"}}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 32 * 1024**2:
                    raise RequestError("request body exceeds the 32 MiB limit")
                body = parse_numbers(json.loads(self.rfile.read(length) or b"{}"))
                if not isinstance(body, dict):
                    raise RequestError("request body must be an object")
            except RequestError as exc:
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            except Exception as exc:  # noqa: BLE001 - a bad body is a client error
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            try:
                payload = decide(body)
            except (RequestError, DecisionError) as exc:
                self._send_json({"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400)
                return
            except Exception as exc:  # a scoring failure is the server's, not a bad body
                print(f"[tensorfold] request error: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                try:
                    self._send_json({"error": {"message": str(exc)}}, status=500)
                except Exception:
                    pass
                return
            self._send_json(payload)

    return Handler
