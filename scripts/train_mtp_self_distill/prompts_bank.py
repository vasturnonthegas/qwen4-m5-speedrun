"""Disjoint training (88) and validation (12) prompts for self-distilled multi-step MTP fine-tuning.

STRICTLY DISJOINT from:
  - eval_suite.SPEED_WORKLOADS (LRU cache, n^2+12n-2007, Apple Silicon unified mem MoE, Cluster-B7 telemetry)
  - eval_suite.QUALITY_TASKS (16 math/code/logic/factual tasks)
  - eval_suite.PPL_PASSAGES (8 calibration passages)
"""
from __future__ import annotations


def chatml(user: str, system: str = "You are a helpful, concise, and accurate assistant.", think: bool = False) -> str:
    suffix = "<think>" if think else "<think></think>"
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{suffix}"
    )


def _make_synthetic_doc(domain: str, unit_prefix: str, section_count: int, needles: dict[int, str]) -> str:
    sections = []
    for i in range(1, section_count + 1):
        extra = f"\n{needles[i]}\n" if i in needles else ""
        sections.append(
            f"### {domain} Module {i:02d}\n"
            f"Controller {unit_prefix}-{i:02d} polls redundant sensors every {20 + (i % 5) * 10} ms across channel "
            f"bus B-{(i % 4) + 1}. Calibration drift is compensated via an exponential moving average with smoothing "
            f"factor alpha = 0.{12 + (i % 7)}. Checksum verification runs CRC-32C over 512-byte frames before archiving "
            f"telemetry snapshots to local flash partition P-{(i % 3) + 1}. Fault counters reset after {30 + i} clean cycles.{extra}"
        )
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# TRAINING PROMPTS (88 diverse prompts across Code, Math, Prose, Structured, Long-Ctx)
# ---------------------------------------------------------------------------
_CODE_TRAIN = [
    "Write a self-contained Python implementation of a thread-safe Token Bucket rate limiter with burst capacity, refill rate, and try_acquire/wait methods.",
    "Implement a Python Trie (prefix tree) supporting insert, search, starts_with, delete, and top-k prefix autocomplete with frequencies.",
    "Write a clean Python Disjoint Set Union (Union-Find) class with path compression and union by rank, plus Kruskal's minimum spanning tree using it.",
    "Implement a binary min-heap priority queue from scratch in Python (without heapq) supporting push, pop, peek, and decrease_key.",
    "Write a Python Bloom filter using bytearray and double hashing with configurable capacity and false-positive rate calculation.",
    "Implement a consistent hashing ring in Python with virtual nodes, add_node, remove_node, and get_node using bisect and hashlib.",
    "Write a Python Fenwick Tree (Binary Indexed Tree) supporting point update, prefix sum, and range sum queries with concise docstrings.",
    "Implement an iterative Segment Tree in Python supporting range minimum queries and point updates in O(log n) time.",
    "Write a Python implementation of A* pathfinding on a 2D grid with obstacles, Manhattan heuristic, and path reconstruction.",
    "Implement Tarjan's strongly connected components algorithm in Python on an adjacency-list directed graph.",
    "Write a clean Python recursive-descent JSON parser supporting objects, arrays, strings, numbers, booleans, and null.",
    "Implement Huffman encoding and decoding in Python with frequency counting, binary tree construction, and bit-string round-trip.",
    "Write a Python function computing Levenshtein edit distance with O(min(m, n)) space and also backtracing the alignment operations.",
    "Implement Kahn's topological sort algorithm in Python with cycle detection and lexicographically smallest ordering.",
    "Write a Python asyncio bounded producer-consumer worker pool with graceful shutdown and per-task timeout handling.",
    "Implement a Skip List in Python supporting O(log n) average search, insert, and delete with randomized level promotion.",
    "Write a C++20 single-producer single-consumer lock-free ring buffer using std::atomic with acquire/release memory ordering.",
    "Implement a Rust generic bounded channel or thread-safe circular buffer using Mutex and Condvar with push and pop methods.",
    "Write a Go worker pool pattern using goroutines, buffered channels, context.Context cancellation, and sync.WaitGroup.",
    "Write a TypeScript strongly-typed EventEmitter class supporting on, off, once, and emit with generic event map types.",
    "Write a C implementation of cache-blocked (tiled) matrix multiplication for float matrices with configurable tile size.",
    "Write a PostgreSQL query using CTEs and window functions (ROW_NUMBER, LAG, SUM OVER) to compute 7-day rolling revenue and retention.",
    "Implement a Python decorator for exponential backoff retry with jitter, configurable exception types, and max attempts.",
    "Write a Python implementation of a Red-Black or AVL tree insertion with left/right rotations and height balance checks.",
    "Implement a Python interval tree or sweep-line algorithm to find the maximum number of concurrent meeting rooms needed.",
    "Write a Python context-managed SQLite connection pool with thread-local checkout, health checks, and clean teardown.",
]

_MATH_TRAIN = [
    "Solve step by step: Find the smallest positive integer solution (x, y) to Pell's equation x^2 - 3y^2 = 1 and generate the next two solutions.",
    "Prove by mathematical induction that for every positive integer n, 1^2 + 2^2 + ... + n^2 = n(n + 1)(2n + 1) / 6.",
    "Evaluate the indefinite integral of x^2 * e^(3x) dx using integration by parts, showing every step and verifying by differentiation.",
    "Find all integer solutions to the linear Diophantine equation 27x + 15y = 12 using the Extended Euclidean Algorithm.",
    "Compute the eigenvalues and normalized eigenvectors of the 2x2 matrix [[4, 2], [1, 3]] and write its spectral decomposition.",
    "Solve the system of congruences: x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7) using the Chinese Remainder Theorem.",
    "Find the closed-form solution to the linear recurrence a_n = 5a_{n-1} - 6a_{n-2} with initial conditions a_0 = 1, a_1 = 4.",
    "Derive the Maclaurin (Taylor at 0) series for f(x) = ln(1 + x) up to x^5, state its radius of convergence, and approximate ln(1.2).",
    "Solve the first-order linear differential equation dy/dx + 2y = 6e^x with initial condition y(0) = 5.",
    "A diagnostic test has 98% sensitivity and 95% specificity for a condition with 1% prevalence. Compute the posterior probability using Bayes' theorem.",
    "Find all positive integers n such that n^2 + 5n + 13 is divisible by n + 2. Show full algebraic justification.",
    "Prove using the AM-GM inequality that for positive reals a, b, c, (a + b)(b + c)(c + a) >= 8abc, and identify when equality holds.",
    "Evaluate the telescoping sum S_n = sum_{k=1}^{n} 1 / (k(k + 2)) in closed form and find its limit as n approaches infinity.",
    "Find the number of non-negative integer solutions to x_1 + x_2 + x_3 + x_4 = 15 with x_1 <= 4 using stars-and-bars and inclusion-exclusion.",
    "Compute the remainder when 3^85 is divided by 13 using Fermat's Little Theorem, showing every modular reduction.",
    "Find the dimensions of the rectangle of maximum area that can be inscribed in a semicircle of radius R = 10.",
    "Find the equation of the plane passing through points A(1, 2, -1), B(3, 0, 2), and C(0, 4, 1) using the vector cross product.",
    "Use Gaussian elimination to solve the 3x3 system: x + 2y - z = 3, 2x - y + 3z = 7, -x + 3y + 2z = 4.",
    "A fair 6-sided die is rolled repeatedly until a 6 appears. Compute the expected number of rolls and the variance using generating functions or conditioning.",
    "Find all quadratic residues modulo 11 and determine whether x^2 ≡ 5 (mod 11) has solutions.",
    "Prove that for any integer n >= 1, the sum of the first n odd positive integers equals n^2, using two different methods.",
    "Compute the determinant and inverse of the 3x3 matrix [[2, 1, 0], [1, 3, 1], [0, 1, 2]] step by step.",
]

_PROSE_TRAIN = [
    "Explain how TCP BBR congestion control differs from loss-based algorithms like CUBIC, covering bottleneck bandwidth estimation, RTprop probing, and pacing.",
    "Explain PostgreSQL's Multi-Version Concurrency Control (MVCC) architecture, tuple visibility headers (xmin/xmax), transaction ID wraparound, and autovacuum.",
    "Describe how modern x86-64 and ARM64 CPUs perform virtual-to-physical address translation using multi-level page tables, TLBs, huge pages, and TLB shootdowns.",
    "Explain the Raft distributed consensus algorithm in detail, covering leader election, log replication, term numbers, safety guarantees, and log compaction.",
    "Compare LSM-trees and B+-trees for write-heavy storage engines, analyzing write amplification, read amplification, space amplification, and compaction strategies.",
    "Explain how out-of-order superscalar processors execute instructions using register renaming, reservation stations, the reorder buffer, and speculative retirement.",
    "Describe how HTTP/3 over QUIC eliminates transport-layer head-of-line blocking, supports 0-RTT connection resumption, and handles connection migration.",
    "Explain Git's internal content-addressed storage model: blobs, trees, commits, refs, loose objects, packfiles, and delta compression.",
    "Walk through the TLS 1.3 full handshake step by step, explaining ephemeral Diffie-Hellman key exchange, HKDF key schedule, and forward secrecy.",
    "Explain generational garbage collection vs concurrent region-based collectors like G1 and ZGC, covering write barriers, remembered sets, and pause-time tradeoffs.",
    "Describe Static Single Assignment (SSA) form in optimizing compilers, phi nodes, dominance frontiers, and how SSA simplifies dead-code elimination and register allocation.",
    "Explain how NVMe SSDs communicate with the host CPU via PCIe submission/completion queue pairs, doorbell registers, MSI-X interrupts, and DMA scatter-gather lists.",
    "Explain Linux container isolation using namespaces (pid, net, mnt, user), cgroups v2 resource controllers, seccomp-bpf filters, and OverlayFS copy-on-write layers.",
    "Describe IEEE 754 binary floating-point representation, covering sign/exponent/mantissa fields, subnormal numbers, NaN payloads, and catastrophic cancellation.",
    "Explain Apache Kafka's distributed commit log architecture: topics, partitions, ISR replication, consumer group rebalancing, and zero-copy sendfile delivery.",
    "Explain how FlashAttention achieves exact scaled dot-product attention in O(N) HBM memory using SRAM tiling, online softmax rescaling, and backward recomputation.",
    "Describe Redis's single-threaded event loop architecture, I/O multiplexing (epoll/kqueue), RDB fork-based snapshots, and AOF persistence durability tradeoffs.",
    "Explain SIMD vectorization on ARM NEON and x86 AVX-512, covering data alignment, loop unrolling, predication/masking, and horizontal reduction costs.",
    "Explain OAuth 2.0 Authorization Code flow with PKCE (Proof Key for Code Exchange) and why it mitigates authorization code interception attacks.",
    "Compare convolutional neural networks and Vision Transformers in terms of inductive bias, receptive field growth, positional encoding, and scaling behavior.",
    "Explain DNSSEC's cryptographic chain of trust from the root zone KSK/ZSK through DS and RRSIG records, and how NSEC3 provides authenticated denial of existence.",
    "Explain how modern branch predictors (bimodal, gshare, TAGE) work and why branch misprediction penalties grow with deeper instruction pipelines.",
    "Describe Kubernetes pod scheduling, kubelet container lifecycle management, CRI/CNI/CSI interfaces, and how etcd Raft consensus stores cluster state.",
    "Explain WebAssembly's stack-based bytecode execution model, linear memory bounds checking, module instantiation, and WASI capability-based security.",
]

_STRUCTURED_TRAIN = [
    "Generate a production-ready Kubernetes Deployment and HorizontalPodAutoscaler YAML manifest for a stateless Go API service with readiness probes and resource limits.",
    "Write an OpenAPI 3.1 JSON specification snippet for a bookstore REST API with GET /books/{id} and POST /books endpoints including schemas and error responses.",
    "Write a GitHub Actions CI workflow YAML file that runs pytest with coverage, ruff linting, and mypy type-checking across Python 3.11 and 3.12 with pip caching.",
    "Create a concise Markdown comparison table of SQLite, PostgreSQL, DuckDB, and ClickHouse across storage layout, concurrency model, primary workload, and indexing.",
    "Explain the biochemical role of ATP synthase in oxidative phosphorylation and how the proton motive force drives rotary catalysis.",
    "Summarize the key architectural differences between RISC-V and ARMv9 instruction sets, including privilege modes, vector extensions, and licensing.",
    "Explain why ocean thermohaline circulation is sensitive to freshwater influx in the North Atlantic and what physical mechanisms drive deep water formation.",
    "Outline a systematic incident-response checklist for diagnosing a sudden 10x p99 latency spike in a distributed microservices checkout pipeline.",
    "Provide a clear step-by-step troubleshooting guide for diagnosing memory leaks in a long-running Python FastAPI service using tracemalloc and objgraph.",
    "Explain how modern lithium-iron-phosphate (LFP) battery cathodes differ from NMC cathodes in energy density, thermal runaway threshold, and cycle life.",
]

_LONG_CTX_TRAIN = [
    (
        _make_synthetic_doc(
            "Avionics Flight Bus", "AV", 16,
            {
                2: "FLIGHT LIMIT: Actuator hydraulic pressure floor on Wing-L2 is 206.5 bar (transducer TR-4418).",
                7: "TELEMETRY EVENT: Pitch gyro B experienced a 14.2 ms transient dropout at altitude 11,450 m on flight FL-892.",
                13: "CHECKSUM KEY: Avionics firmware build 7.3.1 uses validation token 'zephyr-sigma-3109' for boot verification.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the hydraulic pressure floor and transducer ID for Wing-L2?\n"
        + "2. At what altitude and flight number did pitch gyro B drop out?\n"
        + "3. What validation token does firmware build 7.3.1 use?"
    ),
    (
        _make_synthetic_doc(
            "Solar Microgrid Inverter", "INV", 16,
            {
                3: "GRID SPEC: Inverter Bank West-4 trips on over-voltage at 638.4 V DC (breaker BRK-772).",
                9: "MAINTENANCE LOG: Harmonic filter bank H-03 was replaced on 2026-02-14 after THD reached 4.8%.",
                14: "DISPATCH CODE: Emergency islanding mode authorization key is 'solstice-kilo-5502' with 180 ms transfer time.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the over-voltage trip threshold and breaker ID for Inverter Bank West-4?\n"
        + "2. When was harmonic filter bank H-03 replaced and what THD triggered it?\n"
        + "3. What is the emergency islanding authorization key and transfer time?"
    ),
    (
        _make_synthetic_doc(
            "Cold-Chain Bioreactor Vault", "CRYO", 16,
            {
                4: "STORAGE ALERT: Vault Chamber C-09 requires liquid nitrogen vapor ceiling of -152.5 C (probe PT-608).",
                10: "CALIBRATION NOTE: Backup compressor unit COMP-22 ran for 47 minutes during utility brownout on 2026-04-03.",
                15: "BATCH RECORD: Vaccine lot VAX-904B carries chain-of-custody hash 'amber-lotus-8824' signed by QA-05.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the vapor temperature ceiling and probe ID for Vault Chamber C-09?\n"
        + "2. Which backup compressor ran on 2026-04-03 and for how long?\n"
        + "3. What is the chain-of-custody hash for lot VAX-904B?"
    ),
    (
        _make_synthetic_doc(
            "Rail Signaling Interlocking", "SIG", 16,
            {
                3: "TRACK RULE: Junction Switch J-19 enforces a turnout speed ceiling of 45 km/h (relay box RB-312).",
                8: "FAULT REPORT: Axle counter AC-44 logged a phantom occupancy lasting 9.6 seconds during sleet storm on sector North-7.",
                12: "ACCESS TOKEN: Wayside diagnostic console v2.9 requires operator digest 'iron-rail-6490' refreshed weekly.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the turnout speed ceiling and relay box ID for Junction Switch J-19?\n"
        + "2. Which axle counter logged a phantom occupancy and how long did it last?\n"
        + "3. What operator digest does diagnostic console v2.9 require?"
    ),
    (
        _make_synthetic_doc(
            "Oceanographic Buoy Telemetry", "BUOY", 16,
            {
                5: "SENSOR SPEC: Acoustic Doppler profiler ADP-11 measures current profiles down to 850 m depth at 75 kHz.",
                11: "DRIFT ALERT: Buoy Station Pacific-08 slipped its mooring anchor by 1.4 nautical miles on 2026-01-22.",
                15: "UPLINK CONFIG: Iridium satellite burst packet header uses station tag 'coral-echo-2197' every 6 hours.",
            },
        )
        + "\n\nAnswer concisely:\n1. What depth and frequency does Acoustic Doppler profiler ADP-11 operate at?\n"
        + "2. How far did Buoy Station Pacific-08 drift and on what date?\n"
        + "3. What station tag is used in the Iridium satellite packet header?"
    ),
    (
        _make_synthetic_doc(
            "Semiconductor Fab Lithography", "LITHO", 16,
            {
                2: "OPTICS SPEC: EUV Scanner Bay-04 maintains collector mirror vacuum at 1.2e-7 mbar (gauge VG-519).",
                9: "YIELD NOTE: Reticle stage R-02 exhibited 0.38 nm overlay drift across wafer lot WL-7310.",
                14: "RECIPE ID: Photoresist bake profile 'quartz-neon-4713' specifies 115.0 C post-exposure bake for 60 seconds.",
            },
        )
        + "\n\nAnswer concisely:\n1. What vacuum pressure and gauge ID are specified for EUV Scanner Bay-04?\n"
        + "2. What overlay drift did reticle stage R-02 exhibit and on which wafer lot?\n"
        + "3. What are the recipe ID and bake temperature/duration for the photoresist?"
    ),
]

TRAIN_PROMPTS: list[dict] = (
    [{"id": f"train_code_{i:02d}", "category": "code", "max_tokens": 144, "prompt": chatml(p)} for i, p in enumerate(_CODE_TRAIN)]
    + [{"id": f"train_math_{i:02d}", "category": "math", "max_tokens": 144, "prompt": chatml(p)} for i, p in enumerate(_MATH_TRAIN)]
    + [{"id": f"train_prose_{i:02d}", "category": "prose", "max_tokens": 144, "prompt": chatml(p)} for i, p in enumerate(_PROSE_TRAIN)]
    + [{"id": f"train_struct_{i:02d}", "category": "structured", "max_tokens": 144, "prompt": chatml(p)} for i, p in enumerate(_STRUCTURED_TRAIN)]
    + [{"id": f"train_long_{i:02d}", "category": "long_ctx", "max_tokens": 128, "prompt": chatml(p)} for i, p in enumerate(_LONG_CTX_TRAIN)]
)

# ---------------------------------------------------------------------------
# VALIDATION PROMPTS (12 completely disjoint prompts for honest model selection!)
# ---------------------------------------------------------------------------
_VAL_RAW = [
    ("val_code_01", "code", 160, "Write a clean Python implementation of the Knuth-Morris-Pratt (KMP) substring search algorithm including prefix table construction and finding all occurrences."),
    ("val_code_02", "code", 160, "Write a self-contained Python circular deque (double-ended queue) backed by a fixed-size list supporting append, appendleft, pop, popleft, and automatic resizing."),
    ("val_code_03", "code", 160, "Implement a C++17 bump/arena memory allocator supporting aligned allocations, reset, and remaining capacity reporting."),
    ("val_math_01", "math", 160, "Prove step by step that the square root of 3 is irrational using proof by contradiction."),
    ("val_math_02", "math", 160, "Find all local extrema and inflection points of f(x) = x^3 - 6x^2 + 9x + 1 using the first and second derivative tests."),
    ("val_math_03", "math", 160, "Solve the congruence 7x ≡ 5 (mod 26) using the Extended Euclidean Algorithm and verify your answer."),
    ("val_prose_01", "prose", 160, "Explain how SSD Flash Translation Layers (FTL) manage logical-to-physical mapping, wear leveling, garbage collection, and TRIM commands."),
    ("val_prose_02", "prose", 160, "Explain how gRPC uses HTTP/2 stream multiplexing, Protocol Buffers binary wire encoding, flow control, and deadline propagation."),
    ("val_prose_03", "prose", 160, "Explain the MESI cache coherence protocol in multicore processors, describing each state transition and false sharing mitigation."),
    ("val_struct_01", "structured", 160, "Write a concise Terraform HCL configuration deploying an AWS S3 bucket with versioning, AES256 server-side encryption, and public access blocked."),
    ("val_logic_01", "logic", 160, "Five engineers (Elena, Frank, Grace, Hector, Iris) sit in a row. Elena is immediately left of Frank. Grace is at an end. Hector is between Frank and Iris. Determine all valid left-to-right seating orders."),
    (
        "val_long_01", "long_ctx", 140,
        _make_synthetic_doc(
            "Datacenter Chiller Plant", "CHIL", 18,
            {
                4: "THERMAL SPEC: Chiller Loop South-3 supply water setpoint is 11.4 C at 920 L/min flow (meter FM-805).",
                10: "ALARM LOG: Glycol pump GP-06 tripped on over-current (42.8 A) on 2026-03-17 for 3.5 minutes.",
                16: "FIRMWARE NOTE: BMS controller v5.2 uses commissioning passphrase 'glacier-pulse-9304' for Modbus writes.",
            },
        )
        + "\n\nAnswer concisely:\n1. What are the supply water setpoint, flow rate, and meter ID for Chiller Loop South-3?\n"
        + "2. Which glycol pump tripped on 2026-03-17 and at what current?\n"
        + "3. What passphrase does BMS controller v5.2 use for Modbus writes?"
    ),
]

VAL_PROMPTS: list[dict] = [
    {"id": pid, "category": cat, "max_tokens": mt, "prompt": chatml(p)}
    for pid, cat, mt, p in _VAL_RAW
]
