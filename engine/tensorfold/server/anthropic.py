"""Anthropic Messages API (/v1/messages and /v1/messages/count_tokens) compatibility shim."""

from __future__ import annotations

import json
import traceback
import uuid
from typing import Any

from tensorfold.engine import grammar
from tensorfold.server.cancellation import RequestCancelled, socket_cancellation
from tensorfold.server.errors import CapacityError, RequestError
from tensorfold.server.messages import normalize_messages
from tensorfold.server.request_options import coerce_effort, parse_numbers
from tensorfold.server.tool_policy import ToolCallPolicy
from tensorfold.server.tools import active_tool_specs, parse_tool_calls_from_content, stream_tool_call_deltas, tool_choice_requires_call


def _send_anthropic_error(handler: Any, exc: BaseException, *, status: int | None = None) -> None:
    if isinstance(exc, CapacityError):
        code, kind = 529, "overloaded_error"
    elif isinstance(exc, RequestError):
        code, kind = status or 400, "invalid_request_error"
    else:
        code, kind = status or 500, "api_error"
    payload = {
        "type": "error",
        "error": {
            "type": kind,
            "message": str(exc) or type(exc).__name__,
        },
    }
    handler._send_json(payload, status=code)


def _anthropic_usage(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> dict[str, int]:
    """Map total prompt tokens and cached prefix tokens to Anthropic's additive usage fields."""

    cached = max(0, int(cached_tokens))
    uncached = max(0, int(prompt_tokens) - cached)
    return {
        "input_tokens": uncached,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
        "output_tokens": int(completion_tokens),
    }


def _anthropic_stop_reason(reply: dict[str, Any], tool_calls: Any) -> tuple[str, str | None]:
    if tool_calls:
        return "tool_use", None
    if reply.get("finish_reason") == "length":
        return "max_tokens", None
    stopped = reply.get("stop_reason")
    if isinstance(stopped, str) and stopped:
        return "stop_sequence", stopped
    return "end_turn", None


def _text_from_blocks(value: Any, *, field_name: str = "content") -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise RequestError(f"{field_name} must be a string or array of content blocks")
    parts: list[str] = []
    for block in value:
        if not isinstance(block, dict):
            raise RequestError(f"{field_name} items must be objects")
        btype = block.get("type")
        if btype == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RequestError("a text content block must include a string 'text'")
            parts.append(text)
        elif btype == "tool_reference":
            name = block.get("tool_name") or block.get("name") or ""
            if name:
                parts.append(f"[tool_reference: {name}]")
        elif btype == "document":
            src = block.get("source") or {}
            if isinstance(src, dict) and src.get("type") == "text" and isinstance(src.get("data"), str):
                parts.append(src["data"])
            else:
                raise RequestError("only text documents are supported by this endpoint")
        elif btype in ("image", "audio", "video"):
            raise RequestError("this server accepts text only; image, audio and video inputs are unsupported")
        else:
            raise RequestError(f"unsupported Anthropic content block type {btype!r}")
    return "".join(parts)


def _extract_system_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        chunks = []
        for item in system:
            if not isinstance(item, dict) or item.get("type") != "text" or not isinstance(item.get("text"), str):
                raise RequestError("system blocks must be objects with type='text' and string 'text'")
            if item["text"]:
                chunks.append(item["text"])
        return "\n\n".join(chunks)
    raise RequestError("system must be a string, array of text blocks, or null")


def _translate_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise RequestError("tools must be an array or null")
    out: list[dict[str, Any]] = []
    for idx, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise RequestError(f"tools[{idx}] must be an object")
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            out.append(tool)
            continue
        name = str(tool.get("name") or "").strip()
        if not name:
            raise RequestError(f"tools[{idx}] must specify a tool name (unsupported server tool type {tool.get('type')!r})")
        schema = tool.get("input_schema")
        if schema is None:
            schema = {"type": "object", "properties": {}}
        if not isinstance(schema, dict):
            raise RequestError(f"tools[{idx}].input_schema must be a JSON object")
        fn: dict[str, Any] = {"name": name, "parameters": schema}
        if isinstance(tool.get("description"), str) and tool["description"]:
            fn["description"] = tool["description"]
        out.append({"type": "function", "function": fn})
    return out


def _translate_tool_choice(choice: Any) -> tuple[Any, bool | None]:
    if choice is None:
        return None, None
    if isinstance(choice, str):
        return choice, None
    if not isinstance(choice, dict):
        raise RequestError("tool_choice must be an object or null")
    disable_parallel = choice.get("disable_parallel_tool_use")
    if disable_parallel is not None and type(disable_parallel) is not bool:
        raise RequestError("tool_choice.disable_parallel_tool_use must be a boolean")
    parallel_calls = None if disable_parallel is None else (not disable_parallel)
    ctype = str(choice.get("type") or "").lower()
    if ctype == "auto":
        return "auto", parallel_calls
    if ctype == "none":
        return "none", parallel_calls
    if ctype == "any":
        return "required", parallel_calls
    if ctype == "tool":
        name = str(choice.get("name") or "").strip()
        if not name:
            raise RequestError("tool_choice of type 'tool' must include a non-empty name")
        return {"type": "function", "function": {"name": name}}, parallel_calls
    raise RequestError(f"unsupported tool_choice type {choice.get('type')!r}")


def _translate_messages(raw_system: Any, raw_messages: Any, *, allow_images: bool = False) -> tuple[list[dict[str, Any]], str | None]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise RequestError("messages must be a non-empty list")
    out: list[dict[str, Any]] = []
    sys_text = _extract_system_text(raw_system)
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    mid_effort: str | None = None

    for msg in raw_messages:
        if not isinstance(msg, dict):
            raise RequestError("each message must be an object")
        role = msg.get("role")
        content = msg.get("content")
        # Tolerate mid-conversation effort messages emitted by Pi / Anthropic SDKs.
        if role == "system":
            if isinstance(msg.get("output_config"), dict) and isinstance(msg["output_config"].get("effort"), str):
                mid_effort = msg["output_config"]["effort"]
            text = _extract_system_text(content) if content else ""
            if text:
                out.append({"role": "system", "content": text})
            continue
        if role not in ("user", "assistant"):
            raise RequestError(f"Anthropic message role must be 'user' or 'assistant', got {role!r}")

        if role == "user":
            if isinstance(content, str) or content is None:
                out.append({"role": "user", "content": content or ""})
                continue
            if not isinstance(content, list):
                raise RequestError("user message content must be a string or list of content blocks")
            pending_parts: list[dict[str, Any]] = []

            def flush_user_parts() -> None:
                if not pending_parts:
                    return
                if allow_images and any(p.get("type") == "image_url" for p in pending_parts):
                    out.append({"role": "user", "content": list(pending_parts)})
                else:
                    out.append({"role": "user", "content": "".join(p["text"] for p in pending_parts)})
                pending_parts.clear()

            for block in content:
                if not isinstance(block, dict):
                    raise RequestError("message content blocks must be objects")
                btype = block.get("type")
                if btype == "tool_result":
                    flush_user_parts()
                    call_id = str(block.get("tool_use_id") or "").strip()
                    if not call_id:
                        raise RequestError("tool_result block requires a tool_use_id")
                    tr_text = _text_from_blocks(block.get("content"), field_name="tool_result.content")
                    if block.get("is_error") and not tr_text:
                        tr_text = "Error"
                    out.append({"role": "tool", "tool_call_id": call_id, "content": tr_text})
                elif btype == "text":
                    if not isinstance(block.get("text"), str):
                        raise RequestError("text block must include a string 'text'")
                    pending_parts.append({"type": "text", "text": block["text"]})
                elif btype == "image":
                    if not allow_images:
                        raise RequestError("this server accepts text only; image inputs are unsupported")
                    src = block.get("source") or {}
                    if isinstance(src, dict) and src.get("type") == "base64":
                        media = str(src.get("media_type") or "image/png")
                        data = str(src.get("data") or "")
                        pending_parts.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}})
                    elif isinstance(src, dict) and src.get("type") == "url" and isinstance(src.get("url"), str):
                        pending_parts.append({"type": "image_url", "image_url": {"url": src["url"]}})
                    else:
                        raise RequestError("invalid image block source")
                else:
                    text = _text_from_blocks([block], field_name="message content")
                    pending_parts.append({"type": "text", "text": text})
            flush_user_parts()
            continue

        # assistant message
        if isinstance(content, str) or content is None:
            out.append({"role": "assistant", "content": content or ""})
            continue
        if not isinstance(content, list):
            raise RequestError("assistant message content must be a string or list of content blocks")
        text_chunks: list[str] = []
        thinking_chunks: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                raise RequestError("message content blocks must be objects")
            btype = block.get("type")
            if btype == "text":
                if not isinstance(block.get("text"), str):
                    raise RequestError("assistant text block must include a string 'text'")
                text_chunks.append(block["text"])
            elif btype == "thinking":
                if isinstance(block.get("thinking"), str):
                    thinking_chunks.append(block["thinking"])
            elif btype == "redacted_thinking":
                continue
            elif btype == "tool_use":
                name = str(block.get("name") or "").strip()
                if not name:
                    raise RequestError("tool_use block requires a name")
                cid = str(block.get("id") or f"call_{uuid.uuid4().hex[:24]}")
                raw_input = block.get("input")
                if raw_input is None:
                    raw_input = {}
                if isinstance(raw_input, str):
                    args_str = raw_input
                elif isinstance(raw_input, dict):
                    args_str = json.dumps(raw_input, ensure_ascii=False, separators=(",", ":"))
                else:
                    raise RequestError("tool_use.input must be an object")
                tool_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                })
            else:
                raise RequestError(f"unsupported assistant content block type {btype!r}")
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_chunks)}
        if thinking_chunks:
            assistant_msg["reasoning_content"] = "".join(thinking_chunks)
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        out.append(assistant_msg)

    if not out:
        raise RequestError("messages cannot be empty after translation")
    return normalize_messages(out, allow_images=allow_images), mid_effort


def translate_request(body: dict[str, Any], app: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], ToolCallPolicy, int, float, bool]:
    """Translate an Anthropic /v1/messages request into ChatApp arguments."""

    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    allow_images = getattr(app, "vision", None) is not None
    messages, mid_effort = _translate_messages(body.get("system"), body.get("messages"), allow_images=allow_images)
    translated_tools = _translate_tools(body.get("tools"))
    openai_choice, parallel_calls = _translate_tool_choice(body.get("tool_choice"))
    try:
        tools = active_tool_specs(translated_tools or None, openai_choice)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc

    policy_body: dict[str, Any] = {}
    if parallel_calls is not None:
        policy_body["parallel_tool_calls"] = parallel_calls
    tool_policy = ToolCallPolicy(policy_body)

    sampling_src: dict[str, Any] = {}
    for k in ("temperature", "top_p", "top_k", "seed", "draft", "cache_prefix_len", "max_tokens"):
        if k in body and body[k] is not None:
            sampling_src[k] = body[k]
    if body.get("stop_sequences") is not None:
        sampling_src["stop"] = body["stop_sequences"]

    thinking_cfg = body.get("thinking")
    if thinking_cfg is not None:
        if not isinstance(thinking_cfg, dict):
            raise RequestError("thinking must be an object or null")
        ttype = str(thinking_cfg.get("type") or "").lower()
        if ttype == "disabled":
            sampling_src["enable_thinking"] = False
        elif ttype == "enabled":
            sampling_src["enable_thinking"] = True
            if thinking_cfg.get("budget_tokens") is not None:
                sampling_src["thinking_budget"] = thinking_cfg["budget_tokens"]
        elif ttype == "adaptive":
            sampling_src["enable_thinking"] = True
        else:
            raise RequestError(f"unsupported thinking.type {thinking_cfg.get('type')!r}")

    output_cfg = body.get("output_config")
    effort = mid_effort
    if output_cfg is not None:
        if not isinstance(output_cfg, dict):
            raise RequestError("output_config must be an object or null")
        if output_cfg.get("effort") is not None:
            if not isinstance(output_cfg["effort"], str):
                raise RequestError("output_config.effort must be a string")
            effort = output_cfg["effort"]
        fmt = output_cfg.get("format")
        if fmt is not None:
            if not isinstance(fmt, dict):
                raise RequestError("output_config.format must be an object")
            if fmt.get("type") == "json_schema":
                sampling_src["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "output", "schema": fmt.get("schema") or {}, "strict": True},
                }
            elif fmt.get("type") == "text":
                pass
            else:
                raise RequestError(f"unsupported output_config.format type {fmt.get('type')!r}")

    if effort is not None:
        normalized_effort = effort.strip().lower()
        if normalized_effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            raise RequestError("output_config.effort must be low, medium, high, xhigh or max")
        sampling_src["reasoning_effort"] = coerce_effort(normalized_effort, getattr(app, "effort_levels", frozenset()))
        if "enable_thinking" not in sampling_src:
            sampling_src["enable_thinking"] = normalized_effort != "none"

    if tools and tool_choice_requires_call(openai_choice):
        sampling_src["tool_call_required"] = True

    sampling_fields = parse_numbers(sampling_src)
    problem = grammar.refusal(sampling_fields, app)
    if problem:
        raise RequestError(problem)

    max_tokens = sampling_fields.get("max_tokens") or getattr(app, "default_max_tokens", 4096)
    temperature = float(sampling_fields.get("temperature") or 0.0)
    stream = bool(body.get("stream", False))
    return messages, tools, sampling_fields, tool_policy, int(max_tokens), temperature, stream


def _anthropic_content_blocks(reply: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if reply.get("reasoning"):
        blocks.append({"type": "thinking", "thinking": str(reply["reasoning"]), "signature": "tensorfold"})
    text = str(reply.get("content") or "")
    calls = reply.get("tool_calls") or []
    if text or (not calls and not blocks):
        blocks.append({"type": "text", "text": text})
    for tc in calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            parsed_input = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                loaded = json.loads(raw_args)
                parsed_input = loaded if isinstance(loaded, dict) else {"value": loaded}
            except json.JSONDecodeError:
                parsed_input = {}
        else:
            parsed_input = {}
        blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:24]}"),
            "name": str(fn.get("name") or ""),
            "input": parsed_input,
        })
    return blocks


def post_count_tokens(handler: Any, app: Any) -> None:
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 <= length <= 32 * 1024**2:
            handler.close_connection = True
            raise RequestError("request body exceeds the 32 MiB limit")
        body = parse_numbers(json.loads(handler.rfile.read(length) or b"{}"))
        messages, tools, sampling_fields, _, _, _, _ = translate_request(body, app)
        requested = sampling_fields.get("enable_thinking")
        thinking = getattr(app, "enable_thinking", False) if requested is None else bool(requested)
        from tensorfold.server.prompts import prepare_prompt
        from tensorfold.server.prompt_blocks import _REQUEST

        prev = getattr(_REQUEST, "sampling", None)
        _REQUEST.sampling = sampling_fields
        try:
            rendered = prepare_prompt(app, messages, tools or None, thinking, None, sampling_fields)
        finally:
            _REQUEST.sampling = prev
        handler._send_json({"input_tokens": len(rendered.tokens)})
    except RequestError as exc:
        _send_anthropic_error(handler, exc)
    except Exception as exc:
        _send_anthropic_error(handler, exc, status=400)


def post_messages(handler: Any, app: Any) -> None:
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 <= length <= 32 * 1024**2:
            handler.close_connection = True
            raise RequestError("request body exceeds the 32 MiB limit")
        body = parse_numbers(json.loads(handler.rfile.read(length) or b"{}"))
        messages, tools, sampling_fields, tool_policy, max_tokens, temperature, stream = translate_request(body, app)
        asked = body.get("model")
        model_name = str(asked) if isinstance(asked, str) and asked.strip() else str(getattr(app, "served_name", "qwen4"))
    except RequestError as exc:
        _send_anthropic_error(handler, exc)
        return
    except Exception as exc:
        _send_anthropic_error(handler, exc, status=400)
        return

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    cancellation = socket_cancellation(handler.connection) if getattr(app, "accepts_cancellation", False) else None
    sampling_kw: dict[str, Any] = {"sampling": sampling_fields} if getattr(app, "accepts_sampling", False) else {}
    if cancellation is not None:
        sampling_kw["cancellation"] = cancellation

    if not stream:
        try:
            reply = tool_policy.finish(
                app.chat(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    tools=tools or None,
                    **sampling_kw,
                ),
                tools,
                parse_tool_calls_from_content,
            )
        except (BrokenPipeError, ConnectionResetError, RequestCancelled):
            return
        except RequestError as exc:
            _send_anthropic_error(handler, exc)
            return
        except Exception as exc:
            print(f"[tensorfold] anthropic request error: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            _send_anthropic_error(handler, exc, status=500)
            return
        calls = reply.get("tool_calls") or []
        stop_reason, stop_seq = _anthropic_stop_reason(reply, calls)
        payload = {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": _anthropic_content_blocks(reply),
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": _anthropic_usage(
                reply["prompt_tokens"],
                reply.get("cached_tokens", 0),
                reply["completion_tokens"],
            ),
        }
        handler._send_json(payload)
        return

    # Streaming Anthropic SSE response
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-Accel-Buffering", "no")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.close_connection = True

    def emit_event(event_type: str, payload: dict[str, Any]) -> None:
        line = f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        handler.wfile.write(line)
        handler.wfile.flush()

    started = False
    block_index = -1
    open_kind: str | None = None
    tool_block_indices: dict[int, int] = {}

    def ensure_started(prompt_tokens: int = 0, cached_tokens: int = 0) -> None:
        nonlocal started
        if started:
            return
        started = True
        emit_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": _anthropic_usage(prompt_tokens, cached_tokens, 0),
                },
            },
        )

    def close_open_block() -> None:
        nonlocal open_kind
        if open_kind is None:
            return
        if open_kind == "thinking":
            emit_event(
                "content_block_delta",
                {"type": "content_block_delta", "index": block_index,
                 "delta": {"type": "signature_delta", "signature": "tensorfold"}},
            )
        emit_event("content_block_stop", {"type": "content_block_stop", "index": block_index})
        open_kind = None

    def start_block(kind: str, content_block: dict[str, Any]) -> int:
        nonlocal block_index, open_kind
        ensure_started()
        close_open_block()
        block_index += 1
        open_kind = kind
        emit_event("content_block_start", {"type": "content_block_start", "index": block_index, "content_block": content_block})
        return block_index

    def on_start(info: dict[str, int]) -> None:
        ensure_started(info.get("prompt_tokens", 0), info.get("cached_tokens", 0))

    def emit_text_piece(piece: str) -> None:
        if not piece:
            return
        if open_kind != "text":
            start_block("text", {"type": "text", "text": ""})
        emit_event(
            "content_block_delta",
            {"type": "content_block_delta", "index": block_index, "delta": {"type": "text_delta", "text": piece}},
        )

    def emit_tool_deltas(deltas: list[dict[str, Any]]) -> None:
        for tc in deltas:
            tc_idx = int(tc.get("index", 0))
            fn = tc.get("function") or {}
            if tc_idx not in tool_block_indices:
                cid = str(tc.get("id") or f"call_{uuid.uuid4().hex[:24]}")
                name = str(fn.get("name") or "")
                idx = start_block("tool_use", {"type": "tool_use", "id": cid, "name": name, "input": {}})
                tool_block_indices[tc_idx] = idx
            b_idx = tool_block_indices[tc_idx]
            args_piece = str(fn.get("arguments") or "")
            if args_piece:
                emit_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": b_idx,
                     "delta": {"type": "input_json_delta", "partial_json": args_piece}},
                )

    def on_delta(delta: str | dict[str, Any]) -> None:
        ensure_started()
        if tools:
            delta = tool_policy.delta(delta)
            if not delta:
                return
        if isinstance(delta, str):
            emit_text_piece(delta)
            return
        if isinstance(delta, dict):
            if delta.get("reasoning_content"):
                if open_kind != "thinking":
                    start_block("thinking", {"type": "thinking", "thinking": ""})
                emit_event(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": block_index,
                     "delta": {"type": "thinking_delta", "thinking": str(delta["reasoning_content"])}},
                )
            if delta.get("content"):
                emit_text_piece(str(delta["content"]))
            if delta.get("tool_calls"):
                emit_tool_deltas(list(delta["tool_calls"]))

    try:
        reply = tool_policy.finish(
            app.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools or None,
                on_delta=on_delta,
                on_start=on_start,
                **sampling_kw,
            ),
            tools,
            parse_tool_calls_from_content,
        )
        tail = tool_policy.flush()
        if tail:
            emit_text_piece(tail)
        calls = reply.get("tool_calls") or []
        if calls and not reply.get("tool_calls_streamed"):
            for tc_delta in stream_tool_call_deltas(calls):
                emit_tool_deltas(list(tc_delta.get("tool_calls") or []))
            # Ensure tool_use blocks with empty {} arguments receive valid partial JSON.
            for tc_idx, b_idx in tool_block_indices.items():
                raw_args = str(((calls[tc_idx].get("function") or {}).get("arguments")) or "")
                if not raw_args:
                    emit_event(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": b_idx,
                         "delta": {"type": "input_json_delta", "partial_json": "{}"}},
                    )
        ensure_started(reply.get("prompt_tokens", 0), reply.get("cached_tokens", 0))
        if block_index < 0:
            start_block("text", {"type": "text", "text": str(reply.get("content") or "")})
        close_open_block()
        stop_reason, stop_seq = _anthropic_stop_reason(reply, calls)
        emit_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
                "usage": _anthropic_usage(
                    reply["prompt_tokens"],
                    reply.get("cached_tokens", 0),
                    reply["completion_tokens"],
                ),
            },
        )
        emit_event("message_stop", {"type": "message_stop"})
    except (BrokenPipeError, ConnectionResetError, RequestCancelled):
        return
    except RequestError as exc:
        emit_event("error", {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
    except Exception as exc:
        print(f"[tensorfold] anthropic stream error: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        try:
            emit_event("error", {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
        except OSError:
            pass
