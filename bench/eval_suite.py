"""Standardized speed workloads, verifiable quality suite, and PPL calibration corpus for Qwen4-35B-A3B."""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from typing import Any


def chatml(user: str, system: str = "You are a helpful, concise, and accurate assistant.", think: bool = False) -> str:
    """Exact Qwen4 ChatML formatting so every engine receives identical token IDs."""
    suffix = "<think>" if think else "<think></think>"
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{suffix}"
    )


# ---------------------------------------------------------------------------
# Long-context synthetic technical spec (~2,100 tokens) with exact needles
# ---------------------------------------------------------------------------
def _build_long_context_doc() -> str:
    sections = []
    needles = {
        3: "CRITICAL PARAMETER: Cluster-B7 cooling manifold pressure ceiling is strictly 418.7 kPa (sensor ID: MK-9042).",
        11: "INCIDENT NOTE: On 2025-11-19, Router Node East-14 experienced a 73.4 ms failover spike caused by BGP route flapping on ASN 64519.",
        19: "AUDIT ENTRY: The primary SHA-256 verification salt for firmware v4.8.2 is 'quasar-delta-7741', rotated every 90 days.",
        26: "BUDGET CAP: Maximum sustained thermal draw for Rack-12A under liquid immersion is 14.6 kW with delta-T target 6.2 C.",
    }
    for i in range(1, 31):
        extra = f"\n{needles[i]}\n" if i in needles else ""
        sections.append(
            f"## Subsystem Section {i:02d}: Telemetry & Scheduling Bus\n"
            f"Node group G-{i:02d} operates dual-redundant ring buffers with 64-byte cache-line alignment and lock-free "
            f"epoch reclamation. Periodic heartbeat packets traverse fabric switch S-{(i % 6) + 1} at 250 Hz intervals. "
            f"During peak ingestion windows, queue depth histograms are sampled every 40 milliseconds and streamed to the "
            f"regional collector via gRPC over TLS 1.3 with zstd frame compression level 3. Backpressure thresholds engage "
            f"automatically when tail latency p99 exceeds {12 + (i % 7)}.5 ms for three consecutive sampling windows.{extra}"
        )
    return "\n".join(sections)


LONG_DOC = _build_long_context_doc()


# ---------------------------------------------------------------------------
# 1. SPEED WORKLOADS (4 diverse tasks covering high/med/low entropy + long ctx)
# ---------------------------------------------------------------------------
SPEED_WORKLOADS: list[dict[str, Any]] = [
    {
        "id": "code_algo",
        "label": "Python Coding",
        "max_tokens": 256,
        "prompt": chatml(
            "Write a clean, self-contained Python implementation of a thread-safe O(1) LRU cache using a doubly linked "
            "list and a dictionary, including get, put, delete, and a brief usage example. Output code and concise comments.",
            think=False,
        ),
    },
    {
        "id": "math_reason",
        "label": "Math Reasoning",
        "max_tokens": 256,
        "prompt": chatml(
            "Solve step by step: Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. "
            "Show each algebraic step clearly and verify all solutions.",
            think=False,
        ),
    },
    {
        "id": "tech_prose",
        "label": "Technical Prose",
        "max_tokens": 256,
        "prompt": chatml(
            "Explain in clear technical detail how Apple Silicon unified memory differs from discrete GPU VRAM for "
            "running Mixture-of-Experts language models, covering memory bandwidth, cache hierarchy, expert routing "
            "locality, and speculative decoding tradeoffs.",
            think=False,
        ),
    },
    {
        "id": "long_ctx_qa",
        "label": "Long Context (~2.2K)",
        "max_tokens": 160,
        "prompt": chatml(
            f"Read the following engineering document carefully and answer the questions below concisely.\n\n"
            f"{LONG_DOC}\n\n"
            f"Questions:\n"
            f"1. What is the pressure ceiling and sensor ID for Cluster-B7?\n"
            f"2. Which ASN caused the failover spike on Router Node East-14 and how long was it?\n"
            f"3. What is the verification salt for firmware v4.8.2?\n"
            f"4. What is the maximum sustained thermal draw for Rack-12A?",
            think=False,
        ),
    },
]


# ---------------------------------------------------------------------------
# 2. VERIFIABLE QUALITY SUITE (16 automated deterministic checks)
#    4 Math + 4 Executable Python Code + 4 Logic/Instruction + 4 Engram Factual
# ---------------------------------------------------------------------------
def _check_contains_all(patterns: list[str]):
    def fn(text: str) -> tuple[bool, str]:
        low = text.lower()
        missing = [p for p in patterns if not re.search(p, low)]
        return (len(missing) == 0, f"missing={missing}" if missing else "ok")
    return fn


def _check_python_code(test_code: str):
    def fn(text: str) -> tuple[bool, str]:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
        if blocks:
            code = max(blocks, key=len)
        else:
            # Handle unclosed markdown code fence gracefully
            m = re.search(r"```(?:python)?\s*\n(.*)", text, flags=re.S)
            code = m.group(1) if m else text
        script = code + "\n\n" + test_code + "\nprint('__PASS__')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            fname = tf.name
        try:
            proc = subprocess.run(
                [sys.executable, fname],
                capture_output=True,
                text=True,
                timeout=8,
            )
            ok = proc.returncode == 0 and "__PASS__" in proc.stdout
            msg = "ok" if ok else f"rc={proc.returncode} err={proc.stderr.strip()[:160]}"
            return ok, msg
        except Exception as e:
            return False, str(e)
    return fn


QUALITY_TASKS: list[dict[str, Any]] = [
    # --- MATH (4) ---
    {
        "id": "math_01",
        "category": "math",
        "max_tokens": 256,
        "prompt": chatml("Compute the exact value of (17 * 23) + (48 / 6) - (13^2). End your response with 'ANSWER: <number>'."),
        "check": _check_contains_all([r"answer:\s*230\b"]),
    },
    {
        "id": "math_02",
        "category": "math",
        "max_tokens": 300,
        "prompt": chatml("How many positive divisors does 720 have? Show brief prime factorization and end with 'ANSWER: <number>'."),
        "check": _check_contains_all([r"answer:\s*30\b"]),
    },
    {
        "id": "math_03",
        "category": "math",
        "max_tokens": 300,
        "prompt": chatml("If 3x + 5y = 41 and 2x - y = 10, find x + y. End with 'ANSWER: <number>'."),
        "check": _check_contains_all([r"answer:\s*11\b"]),
    },
    {
        "id": "math_04",
        "category": "math",
        "max_tokens": 320,
        "prompt": chatml("What is the remainder when 2^100 is divided by 7? Use modular arithmetic and end with 'ANSWER: <number>'."),
        "check": _check_contains_all([r"answer:\s*2\b"]),
    },
    # --- EXECUTABLE PYTHON CODE (4) ---
    {
        "id": "code_01",
        "category": "code",
        "max_tokens": 320,
        "prompt": chatml(
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges "
            "all overlapping intervals (including touching endpoints like [1,4] and [4,5]) and returns them sorted. "
            "Return only a single ```python code block."
        ),
        "check": _check_python_code(
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n"
        ),
    },
    {
        "id": "code_02",
        "category": "code",
        "max_tokens": 320,
        "prompt": chatml(
            "Write a Python function `longest_unique_substring(s: str) -> int` returning the length of the longest "
            "substring without repeating characters in O(n) time. Return only a single ```python code block."
        ),
        "check": _check_python_code(
            "assert longest_unique_substring('abcabcbb') == 3\n"
            "assert longest_unique_substring('bbbbb') == 1\n"
            "assert longest_unique_substring('pwwkew') == 3\n"
            "assert longest_unique_substring('') == 0\n"
            "assert longest_unique_substring('dvdf') == 3\n"
        ),
    },
    {
        "id": "code_03",
        "category": "code",
        "max_tokens": 512,
        "prompt": chatml(
            "Write a Python function `kth_smallest_bst(values: list[int], k: int) -> int` that builds a binary search "
            "tree by inserting `values` in order (ignoring duplicates) and returns the 1-indexed k-th smallest element. "
            "Return only a single ```python code block."
        ),
        "check": _check_python_code(
            "assert kth_smallest_bst([5,3,6,2,4,1], 3) == 3\n"
            "assert kth_smallest_bst([10,5,15,2,7,12,20], 5) == 12\n"
            "assert kth_smallest_bst([4,2,2,8,1], 2) == 2\n"
        ),
    },
    {
        "id": "code_04",
        "category": "code",
        "max_tokens": 512,
        "prompt": chatml(
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation "
            "supporting +, -, *, / where integer division truncates toward zero (like C/Python int(a/b)). "
            "Return only a single ```python code block."
        ),
        "check": _check_python_code(
            "assert eval_rpn(['2','1','+','3','*']) == 9\n"
            "assert eval_rpn(['4','13','5','/','+']) == 6\n"
            "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"
            "assert eval_rpn(['-7','2','/']) == -3\n"
        ),
    },
    # --- LOGIC & NEEDLE RECALL (4) ---
    {
        "id": "logic_01",
        "category": "logic",
        "max_tokens": 256,
        "prompt": chatml(
            "Alice is taller than Bob. Charlie is shorter than Diana. Bob is taller than Diana. "
            "List all four people from tallest to shortest separated by ' > '."
        ),
        "check": _check_contains_all([r"alice\s*>\s*bob\s*>\s*diana\s*>\s*charlie"]),
    },
    {
        "id": "logic_02",
        "category": "logic",
        "max_tokens": 256,
        "prompt": chatml(
            "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. "
            "How many cents does the ball cost? End with 'ANSWER: <integer> cents'."
        ),
        "check": _check_contains_all([r"answer:\s*5\s*cents"]),
    },
    {
        "id": "logic_03",
        "category": "logic",
        "max_tokens": 256,
        "prompt": chatml(
            "Output valid JSON (no markdown fences) with keys 'language' ('Python'), 'year' (1991), and "
            "'primes' (a list of the first 5 prime numbers)."
        ),
        "check": _check_contains_all([r'"language"\s*:\s*"python"', r'"year"\s*:\s*1991', r"2,\s*3,\s*5,\s*7,\s*11"]),
    },
    {
        "id": "logic_04",
        "category": "logic",
        "max_tokens": 256,
        "prompt": chatml(
            f"{LONG_DOC}\n\nWhat is the exact sensor ID for Cluster-B7 and the ASN from the incident note? Be concise."
        ),
        "check": _check_contains_all([r"mk-9042", r"64519"]),
    },
    # --- ENGRAM / PLE FACTUAL RECALL STRESS TESTS (4) ---
    {
        "id": "fact_01",
        "category": "engram_factual",
        "max_tokens": 128,
        "prompt": chatml("What is the atomic number of Tungsten and its chemical symbol? Answer concisely."),
        "check": _check_contains_all([r"\b74\b", r"\bw\b"]),
    },
    {
        "id": "fact_02",
        "category": "engram_factual",
        "max_tokens": 128,
        "prompt": chatml("In what year was the Treaty of Westphalia signed, ending the Thirty Years' War? Answer concisely."),
        "check": _check_contains_all([r"\b1648\b"]),
    },
    {
        "id": "fact_03",
        "category": "engram_factual",
        "max_tokens": 128,
        "prompt": chatml("What is the capital city of Kazakhstan (current official name) and what river flows through it? Answer concisely."),
        "check": _check_contains_all([r"astana", r"ishim|esil"]),
    },
    {
        "id": "fact_04",
        "category": "engram_factual",
        "max_tokens": 128,
        "prompt": chatml("Who proved Fermat's Last Theorem in 1994/1995, and what conjecture did the proof establish for semistable elliptic curves? Answer concisely."),
        "check": _check_contains_all([r"andrew wiles|wiles", r"taniyama|shimura|modularity"]),
    },
]


# ---------------------------------------------------------------------------
# 3. PERPLEXITY CALIBRATION CORPUS (8 diverse passages for exact NLL/PPL)
# ---------------------------------------------------------------------------
PPL_PASSAGES: list[str] = [
    (
        "Mixture-of-Experts transformers decouple parameter count from per-token FLOPs by routing each hidden state "
        "through a learned gating network to a small subset of feed-forward experts. During single-batch autoregressive "
        "decoding, performance is overwhelmingly bounded by memory bandwidth rather than arithmetic throughput."
    ),
    (
        "def dijkstra(graph, start):\n"
        "    import heapq\n"
        "    dist = {start: 0}\n"
        "    pq = [(0, start)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        "By Euler's theorem, if a and n are coprime positive integers, then a^phi(n) is congruent to 1 modulo n, "
        "where phi(n) denotes Euler's totient function counting integers in [1, n] relatively prime to n."
    ),
    (
        "The Treaty of Westphalia in 1648 reshaped European diplomacy by affirming the territorial sovereignty of "
        "states within the Holy Roman Empire and establishing precedents for multilateral peace congresses."
    ),
    (
        "Квантизація ваг великих мовних моделей дозволяє суттєво зменшити обсяг оперативної пам'яті та прискорити "
        "генерацію токенів на локальному залізі Apple Silicon завдяки зменшенню трафіку через шину пам'яті."
    ),
    (
        "Спекулятивное декодирование с использованием встроенной головы Multi-Token Prediction (MTP) позволяет "
        "проверять сразу несколько токенов за один проход основной модели без какого-либо изменения распределения выходов."
    ),
    (
        '{"service": "inference-gateway", "version": "4.2.1", "metrics": {"ttft_ms": 18.4, "decode_tps": 142.8, '
        '"acceptance_rate": 0.84, "kv_cache_dtype": "q8_0", "active_experts": 8}}'
    ),
    (
        "In Gated DeltaNet architectures, linear attention maintains a fixed-size matrix state updated via a "
        "data-dependent decay factor and rank-one delta rule, avoiding quadratic KV-cache growth across long contexts."
    ),
]
