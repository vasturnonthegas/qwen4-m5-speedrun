"""176 additional 100%-disjoint training prompts (v3 expansion -> 264 total training trajectories, ~40K gen tokens).

STRICTLY DISJOINT from:
  - eval_suite.SPEED_WORKLOADS (LRU cache, n^2+12n-2007, Apple Silicon unified mem MoE, Cluster-B7 telemetry)
  - eval_suite.QUALITY_TASKS (16 math/code/logic/factual tasks)
  - eval_suite.PPL_PASSAGES (8 calibration passages)
  - prompts_bank.VAL_PROMPTS (12 held-out validation prompts)
"""
from __future__ import annotations

from prompts_bank import _make_synthetic_doc, chatml

# ---------------------------------------------------------------------------
# 66 TECHNICAL & GENERAL PROSE PROMPTS (rich, varied phrasing to boost prose k=1..5!)
# ---------------------------------------------------------------------------
_PROSE_V3 = [
    "Explain how modern NVLink and InfiniBand RDMA fabrics accelerate distributed LLM training across multi-node GPU clusters, covering AllReduce, Ring vs Tree collectives, and GPUDirect.",
    "Compare tensor parallelism, pipeline parallelism, sequence parallelism, and ZeRO/FSDP sharding in large-scale transformer training, analyzing communication volume and bubble overhead.",
    "Explain how rotary positional embeddings (RoPE) encode relative token distances via complex-plane rotations, and how YaRN and NTK-aware scaling extend context lengths.",
    "Describe the mechanics of Grouped-Query Attention (GQA) and Multi-Head Latent Attention (MLA) for shrinking KV-cache memory footprints during long-context autoregressive decoding.",
    "Explain PagedAttention and continuous (iteration-level) batching in LLM serving engines, detailing block tables, copy-on-write prefix sharing, and memory fragmentation.",
    "Explain post-training quantization schemes including RTN, GPTQ, AWQ, and SmoothQuant, focusing on activation outliers, Hessian-weighted error compensation, and per-group scaling.",
    "Describe how speculative decoding guarantees mathematically lossless output distributions via rejection sampling, and analyze the tradeoff between draft length, acceptance rate, and verify cost.",
    "Explain the difference between prefill-bound (compute-bound) and decode-bound (memory-bandwidth-bound) phases of LLM inference using the arithmetic intensity roofline model.",
    "Explain how CUDA warps, thread blocks, shared memory bank conflicts, warp divergence, and tensor core MMA instructions govern GPU kernel occupancy and throughput.",
    "Describe the memory hierarchy of modern server CPUs (L1i/L1d, L2, shared L3 victim cache, NUMA nodes), covering cache line prefetching, associativity, and write-back policies.",
    "Explain how Linux epoll and io_uring handle high-concurrency asynchronous I/O, comparing syscall overhead, submission/completion ring buffers, and registered buffers.",
    "Describe how B-trees and B+-trees organize disk pages, handle node splits and merges, support range scans via leaf sibling pointers, and maintain crash safety with WAL.",
    "Explain two-phase commit (2PC) vs Saga patterns for distributed transactions across microservices, detailing coordinator failures, blocking behavior, and compensating actions.",
    "Explain how CockroachDB and Google Spanner achieve external consistency (strict serializability) using TrueTime or Hybrid Logical Clocks combined with multi-Raft consensus.",
    "Describe how Envoy and NGINX reverse proxies implement Layer-7 load balancing, circuit breaking, connection pooling, active health checks, and exponential retry budgets.",
    "Explain how eBPF programs safely execute inside the Linux kernel using the bytecode verifier, JIT compilation, kprobes/tracepoints, and XDP for high-speed packet filtering.",
    "Describe BGP inter-domain routing on the Internet, including AS paths, route selection attributes (LOCAL_PREF, MED), route reflectors, and RPKI origin validation.",
    "Explain how WireGuard achieves high-throughput VPN tunneling using the Noise protocol framework, Curve25519 key exchange, ChaCha20-Poly1305 AEAD, and cryptokey routing.",
    "Explain public-key infrastructure (PKI), X.509 certificate chains, Certificate Transparency logs, OCSP stapling, and automated ACME renewal.",
    "Describe how Zero-Knowledge Succinct Non-Interactive Arguments of Knowledge (zk-SNARKs) convert computations into arithmetic circuits, R1CS constraints, and polynomial commitments.",
    "Explain how WebRTC establishes peer-to-peer media sessions across NATs using ICE, STUN, TURN relays, DTLS-SRTP encryption, and adaptive bitrate control.",
    "Explain how modern JavaScript engines (V8, JavaScriptCore) combine bytecode interpreters, inline caches, hidden classes (shapes), and speculative JIT tiers like TurboFan.",
    "Describe how Rust's borrow checker enforces memory safety without a garbage collector using ownership, lifetimes, non-lexical lifetimes, and Send/Sync concurrency traits.",
    "Explain how LLVM's modular compiler pipeline transforms source code from frontend AST to LLVM IR optimization passes (GVN, LICM, inlining) and target-specific SelectionDAG codegen.",
    "Explain the CAP theorem and PACELC theorem with concrete trade-offs illustrated by DynamoDB, Cassandra, ZooKeeper, and PostgreSQL streaming replication.",
    "Describe how columnar file formats like Apache Parquet and Apache ORC achieve high analytical query performance via dictionary encoding, RLE, bit-packing, and predicate pushdown.",
    "Explain how DuckDB and ClickHouse use vectorized query execution, late materialization, SIMD filtering, and zone maps to scan billions of rows on a single machine.",
    "Explain how HNSW (Hierarchical Navigable Small World) and IVF-PQ indexes accelerate approximate nearest-neighbor vector search in high-dimensional embedding spaces.",
    "Describe how inverted indexes, BM25 scoring, block-max WAND traversal, and finite-state transducers power full-text search engines like Lucene and Tantivy.",
    "Explain how CRDTs (Conflict-free Replicated Data Types) enable collaborative local-first editing without central coordination, contrasting state-based CvRDTs and op-based CmRDTs.",
    "Describe how operational transformation (OT) differs from CRDTs like Yjs and Automerge for real-time collaborative text editing, focusing on tombstones and causal ordering.",
    "Explain how ZFS and Btrfs filesystems provide copy-on-write snapshots, end-to-end Merkle tree data checksums, self-healing scrubs, and RAID-Z parity stripes.",
    "Describe how Linux CFS and EEVDF CPU schedulers allocate fair processor time across runnable tasks using virtual runtime, latency nice values, and red-black trees.",
    "Explain how hardware transactional memory, futexes, spinlocks, MCS queue locks, and Read-Copy-Update (RCU) manage kernel synchronization under high core counts.",
    "Explain how memory allocators like jemalloc and mimalloc reduce lock contention and fragmentation using thread-local caches, size classes, slab arenas, and deferred freeing.",
    "Describe how modern video codecs (AV1, HEVC) compress footage via intra/inter-frame motion estimation, discrete cosine/sine transforms, quantization matrices, and CABAC entropy coding.",
    "Explain how lossless compression algorithms like Zstandard (zstd) combine LZ77 sliding-window match finding with Finite State Entropy (tANS) asymmetric numeral systems.",
    "Explain the architecture of modern diffusion models and rectified flow transformers (DiT), covering noise schedules, score matching, classifier-free guidance, and ODE samplers.",
    "Describe how Direct Preference Optimization (DPO) and Group Relative Policy Optimization (GRPO) align language models without requiring a separate learned reward model or critic.",
    "Explain how LoRA, QLoRA, and DoRA decompose weight updates into low-rank adapters, why initializing B to zero preserves pretrained behavior, and how rank affects expressivity.",
    "Describe how automatic differentiation works in reverse-mode (backpropagation) vs forward-mode, explaining computation graphs, VJP/JVP primitives, and activation checkpointing.",
    "Explain how Adam, AdamW, Lion, and Muon optimizers update neural network parameters, emphasizing decoupled weight decay, momentum variance adaptation, and spectral orthogonalization.",
    "Explain how Kalman filters and Extended Kalman Filters fuse noisy sensor measurements with kinematic motion models for state estimation in robotics and aerospace navigation.",
    "Describe how SLAM (Simultaneous Localization and Mapping) builds consistent 3D maps using visual odometry, loop closure detection, and nonlinear pose-graph optimization.",
    "Explain how Model Predictive Control (MPC) optimizes actuator trajectories over a receding horizon while respecting hard physical safety and saturation constraints.",
    "Describe how phased-array radar and 5G massive MIMO antennas perform electronic beamforming using constructive phase interference and channel state feedback.",
    "Explain how OFDM (Orthogonal Frequency-Division Multiplexing) combats multipath fading in Wi-Fi and LTE using inverse FFT subcarriers and cyclic prefixes.",
    "Describe how lithium-ion battery management systems estimate State of Charge (SoC) and State of Health (SoH) using coulomb counting, OCV curves, and electrochemical impedance.",
    "Explain how CRISPR-Cas9 ribonucleoproteins recognize PAM sequences, generate double-strand DNA breaks, and how base editing and prime editing avoid double-strand breaks.",
    "Describe how mRNA lipid nanoparticles (LNPs) encapsulate nucleic acids, trigger endosomal escape via ionizable lipids, and engage cytosolic ribosomes for antigen expression.",
    "Explain how protein folding predictors like AlphaFold2 use Multiple Sequence Alignments, Evoformer triangle attention, and SE(3)-equivariant invariant point attention.",
    "Describe how synchrotron light sources and cryo-electron microscopy (cryo-EM) resolve atomic-resolution biomolecular structures and their complementary strengths.",
    "Explain the physics of nuclear fusion confinement in tokamaks vs stellarators, covering toroidal magnetic shear, plasma edge-localized modes (ELMs), and the Lawson criterion.",
    "Describe how Extreme Ultraviolet (EUV) lithography generates 13.5 nm light from tin plasma droplets, uses Bragg multilayer molybdenum-silicon mirrors, and mitigates stochastic defects.",
    "Explain how modern FinFET and Gate-All-Around (GAA) nanosheet transistors suppress short-channel leakage effects compared to planar MOSFETs at sub-3nm process nodes.",
    "Describe how DRAM cells store charge in 1T1C trench/stacked capacitors, why periodic refresh and row activation/precharge timings (tRCD, tRP, tRAS) exist, and how Rowhammer occurs.",
    "Explain how NAND flash memory stores multiple bits per cell (TLC/QLC) via floating-gate or charge-trap voltage thresholds, and why LDPC error correction is mandatory.",
    "Describe how central banks implement monetary policy using open market operations, reserve interest corridors, forward guidance, and quantitative tightening.",
    "Explain the Black-Scholes-Merton option pricing framework, delta-gamma hedging, implied volatility smiles, and why fat-tailed market returns violate geometric Brownian motion.",
    "Describe how double-entry accounting ledgers maintain invariant balance equations, handle accrual revenue recognition, and prevent race conditions in high-volume payment systems.",
    "Explain how urban congestion pricing, dynamic transit signal priority, and induced-demand elasticity interact in metropolitan transportation engineering.",
    "Describe how plate tectonics, mantle convection, subduction slab pull, and geomagnetic reversals shape oceanic crust age and volcanic island arcs.",
    "Explain how numerical weather prediction models solve primitive Navier-Stokes atmospheric equations on spectral or icosahedral grids with ensemble data assimilation.",
    "Describe how adaptive optics in ground-based astronomical telescopes measure atmospheric wavefront distortion with Shack-Hartmann sensors and deform mirrors at kilohertz rates.",
    "Explain how gravitational wave interferometers like LIGO achieve sub-proton strain sensitivity using Fabry-Perot arm cavities, power recycling, and quantum squeezed light.",
    "Describe how ancient Roman hydraulic concrete (opus caementicium) achieved multi-millennial marine durability through volcanic pozzolanic ash and self-healing lime clasts.",
]

# ---------------------------------------------------------------------------
# 48 CODING PROMPTS (Python, C++, Rust, Go, TS, SQL, Shell — 100% disjoint!)
# ---------------------------------------------------------------------------
_CODE_V3 = [
    "Write a clean Python implementation of a Red-Black or Treap (randomized BST) supporting insert, search, and split/merge operations with concise docstrings.",
    "Implement a Python B-Tree (minimum degree t) supporting search and insertion with full child node splitting and a brief usage example.",
    "Write a self-contained Python LFU (Least Frequently Used) cache with O(1) get and put using frequency buckets and doubly linked lists.",
    "Implement a Python graph library with Bellman-Ford shortest paths (including negative cycle detection) and Floyd-Warshall all-pairs shortest paths.",
    "Write a clean Python implementation of Dinic's maximum flow algorithm with BFS level graphs and DFS blocking flow.",
    "Implement a Python Manacher's algorithm returning the longest palindromic substring in O(n) time, with clear step-by-step comments.",
    "Write a Python implementation of the Rabin-Karp rolling hash substring search algorithm supporting multiple pattern matching.",
    "Implement a Python suffix array construction (doubling algorithm in O(n log n)) plus Kasai's O(n) LCP array builder.",
    "Write a clean Python implementation of a persistent (immutable) singly linked stack and persistent segment tree supporting versioned queries.",
    "Implement a Python coroutine-based cooperative task scheduler from scratch using generators (yield) supporting sleep timers and I/O readiness.",
    "Write a clean Python circuit breaker class supporting CLOSED, OPEN, and HALF_OPEN states, sliding failure window, and thread safety.",
    "Implement a Python Sliding Window Log and Sliding Window Counter rate limiter with monotonic clock support and clean type annotations.",
    "Write a Python implementation of a Merkle Tree supporting leaf hashing, root computation, inclusion proof generation, and proof verification.",
    "Implement a Python expression evaluator using the Shunting-Yard algorithm supporting +, -, *, /, ^, unary minus, and parentheses.",
    "Write a clean Python implementation of a 2D Quadtree for spatial point indexing and axis-aligned bounding-box range queries.",
    "Implement a Python KD-Tree supporting construction from 2D/3D points and nearest-neighbor search with branch-and-bound pruning.",
    "Write a Python implementation of Conway's Game of Life using sparse set coordinates so the grid is unbounded, with step and render methods.",
    "Implement a Python streaming HyperLogLog cardinality estimator with Murmur/SHA hashing, harmonic mean, and small-range linear counting.",
    "Write a Python Count-Min Sketch frequency estimator with configurable width/depth, pairwise independent hashes, and point query.",
    "Implement a Python finite state machine (NFA via Thompson's construction + subset simulation) matching regular expressions with concatenation, |, and *.",
    "Write a clean Python implementation of Prim's minimum spanning tree using a binary heap and adjacency list representation.",
    "Implement a Python topological sort + critical path (longest path in a weighted DAG) scheduler returning earliest/latest start times.",
    "Write a Python implementation of Quickselect (expected O(n) k-th smallest element) with 3-way Dutch National Flag partitioning.",
    "Implement a Python external merge sort that sorts a large iterator of integers using fixed-size memory chunks and k-way heapq merge.",
    "Write a clean Python async HTTP-style semaphore rate-limited batch fetcher skeleton using asyncio.TaskGroup and cancellation handling.",
    "Implement a Python write-ahead log (WAL) key-value store backed by an append-only binary file with CRC32 record framing and crash recovery.",
    "Write a Python implementation of 2D convex hull using Andrew's monotone chain algorithm in O(n log n) time with collinear handling.",
    "Implement a Python matrix class supporting Strassen or standard multiplication, Gaussian elimination solver, and LU decomposition.",
    "Write a Python implementation of a simple byte-pair encoding (BPE) tokenizer trainer and encoder/decoder in under 90 lines.",
    "Implement a Python mini autograd scalar engine (like micrograd) supporting add, mul, pow, tanh, relu, and topological reverse-mode backward().",
    "Write a C++20 thread-safe bounded MPMC queue using std::mutex, std::condition_variable, and a circular ring buffer with move semantics.",
    "Write a C++20 intrusive doubly linked list template class supporting O(1) push_back, pop_front, unlink, and range-based iteration.",
    "Write a C++17 small-buffer-optimized (SBO) fixed-capacity string or flat hash map with linear probing and tombstone deletion.",
    "Implement a C++20 coroutine generator<T> type using std::coroutine_handle with promise_type, begin/end iterators, and RAII cleanup.",
    "Write a Rust implementation of an LRU or TTL cache using HashMap and Vec-backed arena indices (avoiding unsafe raw pointers).",
    "Implement a Rust trait-based binary min-heap priority queue with push, pop, peek, and sift_up/sift_down helpers.",
    "Write a Rust lock-free atomic sequence counter (SeqLock) or atomic reference-counted wrapper demonstrating Acquire/Release/AcqRel ordering.",
    "Write a Go generic concurrent cache with sharded RWMutex buckets, TTL expiration, and background cleanup via context cancellation.",
    "Implement a Go singleflight request deduplicator (similar to x/sync/singleflight) preventing cache stampedes with clean concurrency primitives.",
    "Write a Go streaming token-bucket middleware for net/http with per-client IP tracking and periodic idle-entry eviction.",
    "Write a TypeScript async LRU memoizer with inflight promise deduplication, TTL expiry, and generic key/value typing.",
    "Implement a TypeScript reactive Signal / Computed / Effect dependency-tracking primitive (fine-grained reactivity) in ~70 lines.",
    "Write a TypeScript recursive schema validator builder (mini Zod) supporting string, number, object, array, optional, and parse/safeParse.",
    "Write a SQL query (PostgreSQL) implementing gap-and-island sessionization: grouping user click events into sessions separated by >30 minutes.",
    "Write a SQL recursive CTE query (PostgreSQL) traversing an org-chart adjacency table to compute depth, root manager, full path, and subtree headcount.",
    "Write a C implementation of a slab / free-list memory pool allocator with O(1) alloc/free, pointer alignment, and zero fragmentation.",
    "Write a C SIMD-friendly UTF-8 validation function verifying continuation bytes, overlong encodings, and surrogate code point rejection.",
    "Write a clean Bash/POSIX shell script that monitors a directory of JSON log files, aggregates HTTP 5xx rates by endpoint via awk, and alerts safely.",
]

# ---------------------------------------------------------------------------
# 36 MATH, ALGORITHMS & SCIENCE DERIVATION PROMPTS (100% disjoint!)
# ---------------------------------------------------------------------------
_MATH_V3 = [
    "Solve step by step: Find all integer pairs (x, y) satisfying x^2 - y^2 = 105, showing every divisor pair and verifying all solutions.",
    "Prove by strong induction that every integer n >= 2 can be expressed as a product of prime numbers.",
    "Evaluate the definite integral from 0 to pi/2 of sin^3(x) * cos^2(x) dx step by step using substitution.",
    "Find the general solution to the second-order homogeneous ODE y'' - 4y' + 13y = 0, and solve the IVP with y(0) = 2, y'(0) = 1.",
    "Compute the partial fraction decomposition of (5x^2 + 3x + 2) / (x^3 + 2x^2) and integrate it term by term.",
    "Derive the closed-form formula for the sum of the first n cubes: sum_{k=1}^n k^3 = (n(n+1)/2)^2 by induction.",
    "Use Lagrange multipliers to find the maximum and minimum values of f(x, y) = 3x + 4y subject to the constraint x^2 + y^2 = 25.",
    "Find the singular value decomposition (SVD) of the 2x2 matrix A = [[3, 0], [4, 5]] step by step via A^T A.",
    "Solve the linear congruence system: x ≡ 1 (mod 4), x ≡ 4 (mod 9), x ≡ 3 (mod 5) via the Chinese Remainder Theorem.",
    "Compute the remainder when 7^123 is divided by 19 using Fermat's Little Theorem and repeated squaring.",
    "Find the number of derangements D_5 of 5 distinct items using the Principle of Inclusion-Exclusion, showing every term.",
    "Prove that there are infinitely many prime numbers congruent to 3 modulo 4 using a Euclid-style contradiction argument.",
    "Use generating functions to find the closed form of the Fibonacci-like recurrence a_n = 2a_{n-1} + 3a_{n-2} with a_0 = 1, a_1 = 5.",
    "Evaluate the limit as x -> 0 of (e^x - 1 - x - x^2/2) / x^3 using both Taylor series expansion and L'Hopital's rule.",
    "Compute the Fourier sine series coefficients of f(x) = x on the interval (0, pi) and write the first four nonzero terms.",
    "A bag contains 4 red, 5 blue, and 3 green marbles. Three marbles are drawn without replacement. Find the probability of drawing at least one of each color.",
    "Let X ~ Poisson(lambda). Derive both E[X] and Var(X) directly from the probability mass function series.",
    "Prove the Cauchy-Schwarz inequality (sum a_i b_i)^2 <= (sum a_i^2)(sum b_i^2) using the non-negativity of a quadratic polynomial.",
    "Find the radius and interval of convergence of the power series sum_{n=1}^infty ((-1)^n (x - 2)^n) / (n * 3^n), checking both endpoints.",
    "Compute the surface area and volume of a right circular cone of radius r and height h using calculus of revolution.",
    "Solve the recurrence T(n) = 2T(n/2) + n log n using the recursion tree method (beyond standard Master Theorem Case 2).",
    "Prove that a connected graph G with n vertices is a tree if and only if it has exactly n - 1 edges.",
    "Find the shortest distance from the point P(2, -1, 4) to the plane 2x - 3y + 6z = 11 and find the foot of the perpendicular.",
    "Compute the Laplace transform of f(t) = t * e^(-2t) * sin(3t) step by step using frequency shifting and differentiation properties.",
    "Find all complex roots of z^4 + 16 = 0 in both polar and rectangular (a + bi) form and verify their product.",
    "Prove that for any positive real numbers x and y, x/y + y/x >= 2, and extend it to show (a+b+c)(1/a + 1/b + 1/c) >= 9.",
    "Find the orthogonal projection of vector v = (3, -1, 2) onto the subspace spanned by u_1 = (1, 1, 0) and u_2 = (0, 1, 1) via Gram-Schmidt.",
    "Evaluate the improper integral from 0 to infinity of e^(-a*x) * cos(b*x) dx for a > 0 using integration by parts twice.",
    "How many ways can 10 identical coins be distributed into 4 distinct boxes such that each box gets at least 1 and at most 4 coins?",
    "Solve the nonlinear system x + y = 7 and x^3 + y^3 = 133 by factoring and reducing to a quadratic equation.",
    "Compute the directional derivative of f(x, y, z) = x^2 y + y z^3 at point (1, 2, -1) in the direction of vector v = (2, -1, 2).",
    "Prove Wilson's theorem sketch or verify 6! ≡ -1 (mod 7) and use modular inverses to pair elements in (Z/11Z)*.",
    "Derive the escape velocity formula v_e = sqrt(2GM/R) from gravitational potential energy conservation and compute Earth's value.",
    "Derive the Carnot engine efficiency eta = 1 - T_c / T_h from the four isothermal and adiabatic stages of the Carnot cycle.",
    "Find the stationary distribution of the 3-state Markov chain with transition matrix [[0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.5, 0.5]].",
    "Show step by step how to compute the modular inverse of 19 modulo 97 using the Extended Euclidean Algorithm and verify.",
]

# ---------------------------------------------------------------------------
# 16 STRUCTURED CONFIGS / SCHEMAS / CHECKLISTS (JSON, YAML, SQL, Markdown)
# ---------------------------------------------------------------------------
_STRUCTURED_V3 = [
    "Write a concise Docker Compose v3 YAML configuration for a FastAPI web app, PostgreSQL 16 with named volume, and Redis cache with healthchecks.",
    "Write an Nginx reverse-proxy configuration block enabling TLS 1.3, HTTP/2, WebSocket upgrades, gzip compression, and rate limiting.",
    "Generate a valid JSON Schema (Draft 2020-12) for a cloud billing invoice object with line items, currency enum, tax subtotal, and ISO-8601 dates.",
    "Write a Prometheus alert rules YAML file defining high error-rate, p99 latency SLO burn, and disk-space exhaustion alerts for an API service.",
    "Write a PostgreSQL DDL migration script creating normalized tables for an e-commerce order system (users, products, orders, order_items) with constraints and indexes.",
    "Create a structured Markdown comparison matrix of gRPC, GraphQL, REST/JSON, and WebSockets across transport, schema typing, streaming, caching, and browser support.",
    "Write a Makefile for a modern C++20 project with debug/release builds, sanitizer flags (ASan/UBSan), unit test target, and clean formatting.",
    "Write a systemd service unit file for a hardened Rust HTTP daemon with DynamicUser, MemoryMax, ProtectSystem=strict, and automatic restart backoff.",
    "Generate a concise Terraform HCL configuration for an AWS VPC with two public/private subnets, NAT gateway, and route tables.",
    "Write an Ansible playbook YAML that hardens an Ubuntu server: disables root SSH login, configures UFW firewall rules, and enables unattended security upgrades.",
    "Write a GitLab CI YAML pipeline with lint, unit-test, container-build, and manual production-deploy stages using DAG needs and caching.",
    "Create a clear Markdown runbook for safely performing a zero-downtime PostgreSQL major-version upgrade using logical replication.",
    "Write a Cargo.toml and module layout plan for a high-performance Rust CLI log parser using clap, serde, rayon, and memmap2.",
    "Write a pyproject.toml configuration for a modern Python 3.12 library using hatchling, ruff, mypy strict mode, and pytest-asyncio.",
    "Generate a GraphQL SDL schema for a project issue tracker with User, Project, Issue, Comment types, Relay cursor pagination, and mutations.",
    "Create a structured JSON API response contract for a paginated search endpoint including facets, cursor tokens, timing metadata, and RFC-9457 error objects.",
]

# ---------------------------------------------------------------------------
# 10 LONG-CONTEXT EXTRACTION / QA PROMPTS (~900-1400 tokens each, disjoint domains!)
# ---------------------------------------------------------------------------
_LONG_CTX_V3 = [
    (
        _make_synthetic_doc(
            "Geothermal Wellhead Telemetry", "GEO", 12,
            {
                2: "PRESSURE LIMIT: Wellhead Separator W-07 caps steam pressure at 31.4 bar (sensor PS-112).",
                6: "MAINTENANCE LOG: Reinjection pump RP-03 underwent impeller replacement on 2026-05-09 after 4,200 hours.",
                10: "CONTROL KEY: SCADA gateway v3.4 uses operator sync token 'basalt-steam-4081' rotated monthly.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the steam pressure cap and sensor ID for Wellhead Separator W-07?\n"
        + "2. When was reinjection pump RP-03 serviced and after how many hours?\n"
        + "3. What sync token does SCADA gateway v3.4 use?"
    ),
    (
        _make_synthetic_doc(
            "Subsea Cable Repeater Bus", "SUB", 12,
            {
                3: "POWER SPEC: Repeater Node R-14 draws 41.2 W at 1.08 A constant line current (monitor PM-294).",
                7: "OPTICAL EVENT: Span East-05 recorded a 0.62 dB attenuation jump on 2026-06-18 at km 1,412.",
                11: "ADMIN HASH: Line terminal controller v8.1 requires command digest 'trench-fiber-7193'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What power draw, line current, and monitor ID apply to Repeater Node R-14?\n"
        + "2. What attenuation jump happened on Span East-05 and at what distance?\n"
        + "3. What command digest does line terminal controller v8.1 require?"
    ),
    (
        _make_synthetic_doc(
            "Hydroelectric Turbine Governor", "HYD", 12,
            {
                2: "SPEED LIMIT: Francis Turbine Unit T-04 trips on overspeed at 375 RPM (tachometer TC-508).",
                8: "INSPECTION NOTE: Penstock valve PV-02 showed 1.8 mm seal wear during dry outage on 2026-03-29.",
                12: "DISPATCH PASS: Governor PLC firmware v6.0 authenticates via key 'cascade-rotor-2845'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the overspeed trip limit and tachometer ID for Unit T-04?\n"
        + "2. How much seal wear was found on Penstock valve PV-02 and on what date?\n"
        + "3. What authentication key does Governor PLC firmware v6.0 use?"
    ),
    (
        _make_synthetic_doc(
            "Wind Farm Nacelle Array", "WND", 12,
            {
                4: "CUTOUT RULE: Offshore Turbine WT-19 feathers blades at 25.0 m/s gust speed (anemometer AN-661).",
                7: "GEARBOX ALERT: Main bearing MB-09 reached 78.5 C peak temperature on 2026-02-27 for 18 minutes.",
                11: "TELEMETRY ID: Park controller v4.1 signs IEC-61400 frames with tag 'zephyr-blade-9510'.",
            },
        )
        + "\n\nAnswer concisely:\n1. At what wind speed does Offshore Turbine WT-19 feather blades and what is its anemometer ID?\n"
        + "2. What peak temperature did Main bearing MB-09 reach on 2026-02-27?\n"
        + "3. What frame signing tag does Park controller v4.1 use?"
    ),
    (
        _make_synthetic_doc(
            "Automated Warehouse Robotics", "BOT", 12,
            {
                3: "SAFETY SPEC: AMR Fleet Zone Z-06 limits aisle travel speed to 1.8 m/s (lidar LD-402).",
                6: "BATTERY LOG: Charging dock CD-15 reported 12.4 ms contactor bounce on 2026-04-19.",
                10: "FLEET TOKEN: Warehouse orchestrator v9.3 pairs bots using key 'pallet-vector-6328'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the speed limit and lidar ID in AMR Fleet Zone Z-06?\n"
        + "2. What fault did Charging dock CD-15 report on 2026-04-19?\n"
        + "3. What pairing key does Warehouse orchestrator v9.3 use?"
    ),
    (
        _make_synthetic_doc(
            "Particle Accelerator Cryoplant", "CRYO", 12,
            {
                2: "HELIUM SPEC: Superconducting Dipole Sector S-08 operates at 1.92 K superfluid helium (sensor TS-914).",
                8: "QUENCH EVENT: Magnet Q-11 triggered quench heater firing in 4.3 ms on 2026-05-21.",
                11: "INTERLOCK CODE: Cryo-PLC v2.7 validates mode changes with string 'hadron-frost-1764'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What helium temperature and sensor ID are used in Sector S-08?\n"
        + "2. Which magnet quenched on 2026-05-21 and how fast did the heater fire?\n"
        + "3. What validation string does Cryo-PLC v2.7 require?"
    ),
    (
        _make_synthetic_doc(
            "Desalination Reverse Osmosis", "RO", 12,
            {
                3: "MEMBRANE LIMIT: Train B-02 feed pressure ceiling is 68.5 bar (transducer PT-735).",
                9: "CHEMICAL LOG: Antiscalant dosing pump DP-04 recalibrated to 2.4 ppm on 2026-01-15.",
                12: "PLANT HASH: Brine recovery controller v5.5 uses key 'saline-flux-8209'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What is the feed pressure ceiling and transducer ID for Train B-02?\n"
        + "2. What concentration was Antiscalant dosing pump DP-04 recalibrated to?\n"
        + "3. What controller key does Brine recovery controller v5.5 use?"
    ),
    (
        _make_synthetic_doc(
            "Satellite Ground Station", "SAT", 12,
            {
                4: "RF SPEC: Ka-Band Dish Antenna D-03 tracks downlinks at 20.15 GHz with 58.2 dBi gain (LNA-307).",
                7: "PASS LOG: LEO Pass #4418 suffered 1.9 s rain-fade loss of lock on 2026-06-04.",
                10: "UPLINK KEY: Modem baseband v7.0 authenticates CCSDS frames with 'orbit-phase-5146'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What frequency, gain, and LNA ID belong to Ka-Band Dish Antenna D-03?\n"
        + "2. Which LEO pass suffered rain fade and how long was the loss of lock?\n"
        + "3. What CCSDS authentication key does Modem baseband v7.0 use?"
    ),
    (
        _make_synthetic_doc(
            "Tunnel Boring Machine Telemetry", "TBM", 12,
            {
                2: "TORQUE SPEC: Cutterhead Drive C-01 caps operating torque at 18.4 MNm (gauge TG-228).",
                6: "GROUT LOG: Tail-shield grout injector GI-07 cleared a 3.1 bar blockage on 2026-03-11.",
                11: "GUIDANCE ID: Laser guidance station v4.4 tags survey frames with 'granite-bore-3902'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What torque cap and gauge ID belong to Cutterhead Drive C-01?\n"
        + "2. What pressure blockage did Tail-shield grout injector GI-07 clear?\n"
        + "3. What survey frame tag does Laser guidance station v4.4 use?"
    ),
    (
        _make_synthetic_doc(
            "Cleanroom HVAC & Filtration", "FAB", 12,
            {
                3: "PARTICLE SPEC: ISO-3 Bay North-2 holds positive pressure at +24.5 Pa (manometer MN-840).",
                8: "FILTER LOG: ULPA Fan Filter Unit FFU-62 was swapped on 2026-05-02 at 195 Pa delta-P.",
                12: "BMS KEY: Environmental logger v6.8 signs audit trails with 'laminar-air-7452'.",
            },
        )
        + "\n\nAnswer concisely:\n1. What positive pressure and manometer ID apply to ISO-3 Bay North-2?\n"
        + "2. Which FFU was swapped on 2026-05-02 and at what pressure drop?\n"
        + "3. What audit trail key does Environmental logger v6.8 use?"
    ),
]

TRAIN_PROMPTS_V3_EXTRA: list[dict] = (
    [{"id": f"train_v3_prose_{i:02d}", "category": "prose", "max_tokens": 160, "prompt": chatml(p)} for i, p in enumerate(_PROSE_V3)]
    + [{"id": f"train_v3_code_{i:02d}", "category": "code", "max_tokens": 160, "prompt": chatml(p)} for i, p in enumerate(_CODE_V3)]
    + [{"id": f"train_v3_math_{i:02d}", "category": "math", "max_tokens": 160, "prompt": chatml(p)} for i, p in enumerate(_MATH_V3)]
    + [{"id": f"train_v3_struct_{i:02d}", "category": "structured", "max_tokens": 160, "prompt": chatml(p)} for i, p in enumerate(_STRUCTURED_V3)]
    + [{"id": f"train_v3_long_{i:02d}", "category": "long_ctx", "max_tokens": 128, "prompt": chatml(p)} for i, p in enumerate(_LONG_CTX_V3)]
)
