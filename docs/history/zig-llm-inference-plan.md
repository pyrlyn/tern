---
title: Zig LLM inference engine plan (historical)
tags:
  - tern
  - spec
---

> **Historical document.** This is the original planning document for a Zig LLM inference
> engine, first merged into `listepo/workspace` on 2026-11-23
> ([listepo/workspace#15](https://github.com/listepo/workspace/pull/15)). tern grew out of it
> and the actual design differs: tern targets ternary models on Apple Silicon with Metal first,
> while this plan starts with dense CPU models. The current plan is in
> [plan/README.md](../../plan/README.md). The text below is unchanged.

---

# Zig LLM Inference Engine — Implementation Plan

> Status: planning only (no implementation in this PR).  
> Target toolchain: **Zig 0.15+ / current stable** (verified local: Zig **0.17.1** on Ivan’s Mac).  
> Reference model on disk: **PrismML Ternary Bonsai 27B** (voice: “Banzai” → **Bonsai**).

---

## 1. Goals and non-goals

### 1.1 Goals

Build a **self-contained LLM inference runtime in Zig** that:

1. Loads model weights from common on-disk formats (GGUF, safetensors; fp16/bf16/fp32 and common GGUF quants).
2. Runs transformer decode/prefill with a competitive CPU path first (SIMD + threads), with optional GPU backends later.
3. Exposes **OpenAI-compatible** and **Anthropic-compatible** HTTP APIs, including SSE streaming, tool/function calling, stop sequences, and usage accounting.
4. Publishes **public base URLs** for each API surface in config and prints them at startup / via `/v1/models`.
5. Is testable end-to-end against official OpenAI and Anthropic SDKs and against golden logits from llama.cpp / Hugging Face Transformers.

### 1.2 Non-goals (initial releases)

- Training / fine-tuning / LoRA adapters (document extension points only).
- Full multimodal vision/video path in v1 (Bonsai has vision configs; ** defer vision** until text path is solid).
- Distributed multi-node serving.
- Drop-in replacement for every llama.cpp GGUF quirk on day one (track parity as a checklist).

### 1.3 Success criteria (product)

| Criterion | Target |
|-----------|--------|
| API compatibility | Official `openai` and `anthropic` Python SDKs can chat + stream against local server |
| Correctness | Prefill logits within agreed tolerance vs HF / llama.cpp on a fixed prompt set |
| Performance (CPU) | Competitive tokens/s on Apple Silicon vs llama.cpp for same quant/arch on a mid-size Llama/Qwen |
| Operability | Single binary + config file; prints endpoint URLs; graceful cancel; API-key auth |

---

## 2. Reference model: Bonsai (found on Mac)

Voice mentioned “Banzai”; on-disk name is **Bonsai**.

### 2.1 Exact path (do not move/copy)

```
/Users/listepo/.lmstudio/models/prism-ml/Ternary-Bonsai-27B-mlx-2bit/
```

Hub metadata sibling (no weights, ~28K):

```
/Users/listepo/.lmstudio/hub/models/prism-ml/bonsai-27b/
```

### 2.2 Observed metadata (cheap read of `config.json` / hub README)

| Field | Value |
|-------|--------|
| Display / family | PrismML **Bonsai 27B** (ternary / binary Qwen3.x family) |
| HF-style arch | `Qwen3_5ForConditionalGeneration` / `model_type: qwen3_5` |
| Weights file | `model.safetensors` (~7.9 GiB dir; index `total_size` ≈ 8.49 GB) |
| Quantization | MLX-style **2-bit**, `group_size: 128` (ternary Bonsai); not a GGUF quant |
| Text dims | hidden 5120, layers 64, heads 24, KV heads 4 (GQA), head_dim 256, vocab 248320 |
| Context | `max_position_embeddings: 262144` |
| Attention mix | Hybrid: mostly `linear_attention`, every 4th layer `full_attention` |
| RoPE | `rope_theta: 1e7`, `partial_rotary_factor: 0.25`, mRoPE sections `[11,11,10]` |
| Chat template | `chat_template.jinja` present; tokenizer via `tokenizer.json` + `merges.txt` / `vocab.json` |
| Vision | Present in config (`vision_config`, image/video token ids) — **out of scope for early stages** |
| Upstream GGUF (not found locally) | Hub points at `lmstudio-community/Bonsai-27B-GGUF` — useful later; **no `.gguf` of Bonsai found on this Mac** |

### 2.3 Role in this plan

- **Example config `model_path`** → the safetensors directory above.
- **Loader / tokenizer / chat-template tests** → use Bonsai files as fixtures (read-only).
- **Full inference of Bonsai** is **not** stage-0: hybrid linear-attention + MLX 2-bit ternary kernels are a dedicated later stage. Stage-0–MVP target classic Llama/Mistral/Qwen dense transformers (GGUF Q4_K / Q8_0 and fp16 safetensors). Keep Bonsai as the **stretch reference** for Qwen3.5-family + exotic quant.

### 2.4 Search coverage (if path ever moves)

Searched read-only: `~/.cache` (incl. huggingface), `~/.cache/lm-studio` (missing), `~/.lmstudio`, `~/.ollama`, `~/models` (missing), `~/Downloads`, `~/Library/Application Support`, `~/Grok`, `~/apps`, plus Spotlight `mdfind` for `banzai`/`bonsai`. Hit: LM Studio paths above; library code under `mlx_vlm/models/bonsai` (not weights).

---

## 3. Module architecture

### 3.1 Mermaid overview

```mermaid
flowchart TB
  subgraph clients [Clients]
    OAI[OpenAI SDK / curl]
    ANT[Anthropic SDK / curl]
  end

  subgraph http [http_server]
    Router[Router + Auth + CORS]
    OAIH[openai_handlers]
    ANTH[anthropic_handlers]
    SSE[sse_writer]
  end

  subgraph api [api_adapt]
    MapReq[Request mapping]
    MapResp[Response + usage mapping]
    Tools[Tool / function call codec]
  end

  subgraph engine [engine]
    Sched[Scheduler / continuous batching]
    Seq[Sequence + KV slots]
    Sampler[Sampler]
    Model[Model forward]
  end

  subgraph model [model]
    Arch[Arch registry: Llama / Mistral / Qwen]
    Attn[Attention + RoPE + GQA]
    MLP[MLP / SwiGLU]
    Norm[RMSNorm]
  end

  subgraph weights [weights]
    GGUF[gguf_loader]
    ST[safetensors_loader]
    Quant[quant kernels]
    MMap[mmap + validate]
  end

  subgraph tok [tokenize]
    BPE[BPE / SP]
    Chat[Chat template Jinja subset]
    Detok[Streaming detokenizer]
  end

  subgraph cfg [config]
    TOML[TOML / JSON / ZON]
    URLs[openai_base_url / anthropic_base_url]
  end

  OAI --> Router
  ANT --> Router
  Router --> OAIH
  Router --> ANTH
  OAIH --> MapReq
  ANTH --> MapReq
  MapReq --> Sched
  Sched --> Seq
  Sched --> Model
  Model --> Arch
  Arch --> Attn
  Arch --> MLP
  Model --> Quant
  Quant --> GGUF
  Quant --> ST
  GGUF --> MMap
  ST --> MMap
  MapReq --> Chat
  Chat --> BPE
  Model --> Sampler
  Sampler --> Detok
  Detok --> SSE
  SSE --> MapResp
  MapResp --> OAI
  MapResp --> ANT
  TOML --> Router
  TOML --> Sched
  TOML --> URLs
```

### 3.2 Suggested repo layout (new project; not this workspace monorepo forever)

When implementation starts, prefer a dedicated repo (name TBD). Until then this `plan.md` lives in `listepo/workspace`. Proposed tree:

```
zig-llm/                     # or chosen project name
├── build.zig
├── build.zig.zon
├── config.example.toml
├── plan.md                  # this document (or docs/plan.md)
├── src/
│   ├── main.zig             # CLI: serve | bench | tokenize
│   ├── config.zig
│   ├── http/
│   │   ├── server.zig
│   │   ├── auth.zig
│   │   ├── sse.zig
│   │   ├── openai.zig
│   │   └── anthropic.zig
│   ├── api/
│   │   ├── types_openai.zig
│   │   ├── types_anthropic.zig
│   │   └── map.zig
│   ├── weights/
│   │   ├── gguf.zig
│   │   ├── safetensors.zig
│   │   ├── mmap.zig
│   │   └── quant/
│   │       ├── q4_0.zig
│   │       ├── q4_k.zig
│   │       ├── q8_0.zig
│   │       └── … 
│   ├── model/
│   │   ├── registry.zig
│   │   ├── llama.zig
│   │   ├── mistral.zig
│   │   ├── qwen.zig
│   │   ├── attention.zig
│   │   ├── rope.zig
│   │   └── mlp.zig
│   ├── runtime/
│   │   ├── kv_cache.zig
│   │   ├── scheduler.zig
│   │   ├── batch.zig
│   │   └── sampler.zig
│   ├── kernels/
│   │   ├── matmul.zig
│   │   ├── simd.zig
│   │   ├── cpu_threadpool.zig
│   │   └── backend.zig      # CPU | Metal | CUDA | Vulkan (stubs)
│   ├── tokenize/
│   │   ├── bpe.zig
│   │   ├── sentencepiece.zig
│   │   ├── chat_template.zig
│   │   └── detok.zig
│   └── util/
│       ├── log.zig
│       ├── metrics.zig
│       └── cancel.zig
├── tests/
│   ├── unit/…
│   ├── integration/…
│   ├── golden/…
│   └── fuzz/…
├── benches/
│   ├── matmul_bench.zig
│   ├── prefill_bench.zig
│   └── serve_load.zig
└── scripts/
    ├── gen_golden_logits.py
    ├── sdk_conformance_openai.py
    └── sdk_conformance_anthropic.py
```

---

## 4. Weight loading

### 4.1 Formats

| Format | Priority | Notes |
|--------|----------|-------|
| **GGUF** | P0 | Primary path for quantized CPU inference; metadata, tokenizer, chat template often embedded |
| **safetensors** | P0 | fp16/bf16/fp32 and sharded indexes; Bonsai reference is single-file safetensors |
| MLX / bitnet / ternary custom | P2 | Needed for Bonsai-as-served; treat as plugin after dense path works |
| raw `.bin` / PyTorch pickle | Won’t support | Reject with clear error |

### 4.2 GGUF loader requirements

- Parse header, KV metadata, tensor info table; validate magic / version.
- **mmap** tensors by default (`std.fs` + `mmap`); optional `mlock` config flag.
- Support quant types (implement in this order): `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K_S`/`Q4_K_M`, then `Q5_*`, `Q6_K`, `IQ*` as needed.
- Map architecture from GGUF metadata (`general.architecture`, block counts, head counts, RoPE dims, expert counts for MoE later).
- Extract tokenizer model + special tokens + optional chat template string.
- Strict validation: tensor shapes vs arch expectations; fail loud on mismatch.
- Alignment / endianness: follow GGUF spec; test on little-endian hosts first (Apple Silicon, x86_64).

### 4.3 Safetensors loader requirements

- Parse header JSON length + header; bounds-check offsets.
- Support single-file and `*.index.json` sharded layouts.
- Dtypes: `F32`, `F16`, `BF16` first; quantized safetensors (scales/biases side tensors as in Bonsai) later via a `QuantLayout` trait.
- Optional: read sibling `config.json` + `tokenizer.json` + `chat_template.jinja` (Hugging Face layout) — **exactly Bonsai’s layout**.

### 4.4 Architecture registry (first targets)

1. **Llama** (Llama 2/3 style dense)
2. **Mistral** (sliding window optional later; start with full attn if window absent)
3. **Qwen** (Qwen2 / Qwen2.5 dense)  
4. Later: **Qwen3.5 hybrid** (Bonsai) — linear attention layers + full attention interval, mRoPE, partial RoPE

Each arch implements a small interface: `initFromMeta`, `prefill`, `decodeStep`, `embed`, `lmHead`.

### 4.5 Metadata and chat templates

- Prefer GGUF embedded template; else HF `chat_template.jinja`; else built-in named templates (`llama3`, `chatml`, …).
- Store special token ids (`bos`, `eos`, `pad`, `eot`, tool markers) in a `SpecialTokens` struct.
- Document unknown-arch behavior: refuse to serve until `--arch-override` or registry entry exists.

---

## 5. Inference core

### 5.1 Matmul and CPU kernels

- Core GEMM/GEMV in Zig using `@Vector` for SIMD; runtime-detect or compile-time select lane width (NEON on aarch64, AVX2/AVX-512 later on x86_64).
- **Threading**: work-stealing or static row tiling across `n_threads` from config; pin optional.
- **Tiling**: cache-friendly micro-kernels; separate paths for:
  - fp16/bf16/fp32 × fp16/bf16/fp32
  - quantized weight × fp16/fp32 activation (fused dequant dot products for Q4_0 / Q4_K / Q8_0)
- Activation buffers in fp16 or fp32 (config); accumulate in fp32.
- Backend trait:

```text
Backend.cpu | Backend.metal | Backend.cuda | Backend.vulkan
```

CPU is P0. Metal (Apple) P1. CUDA/Vulkan P2. Same graph, different kernel dispatch.

### 5.2 Attention

- Multi-head / GQA: `n_kv_heads` ≤ `n_heads`; repeat KV as needed.
- **RoPE** (incl. NTK / scaled variants via metadata); partial rotary factor for Qwen-family.
- Softmax in fp32; optional FlashAttention-style online softmax later (CPU tiling first).
- Causal mask; sliding window when arch requires it.
- For Bonsai later: dual path `full_attention` vs `linear_attention` per `layer_types`.

### 5.3 KV cache

- **Paged** KV blocks (fixed token page size, e.g. 16/32/64) to reduce fragmentation.
- Per-sequence handle; copy-on-write pages for **prefix caching** (shared system prompt).
- Eviction: LRU on idle sequences; hard limit `max_kv_bytes`.
- Layout: `[layer][page][head][page_tokens][head_dim]` or blocked K/V separately; document and benchmark both if needed.
- Quantized KV optional (P2): Q8_0 / FP8-style for memory.

### 5.4 Sampling

Implement as a pure function over logits (+ prior token ids):

| Feature | Notes |
|---------|-------|
| greedy | argmax |
| temperature | scale logits |
| top-k | |
| top-p (nucleus) | |
| min-p | |
| repetition / frequency / presence penalties | |
| stop sequences | token and string level |
| seed | reproducible RNG |
| logprobs | top-n logprobs in API responses |

Grammar / JSON-mode constrained decoding: P2 (hook after sampler).

### 5.5 Batching and scheduler

- **Continuous batching**: mix prefill chunks and decode steps; iteration scheduler picks ready sequences.
- Fairness: FCFS with optional priority; cap `max_batch_tokens` and `max_sequences`.
- Prefill chunking to bound TTFT under load.
- Cancellation: cooperative flag per sequence (HTTP disconnect / `Abort`).

### 5.6 Forward pass sketch (logical)

```text
tokens → embed → for layer in layers:
  rmsnorm → qkv → rope → attn(kv_cache) → residual
  rmsnorm → mlp → residual
→ final norm → lm_head → logits → sampler → next token
```

---

## 6. Tokenization

### 6.1 Algorithms

- **BPE** from `tokenizer.json` / GGUF vocab+merges (Bonsai has both `tokenizer.json` and `merges.txt`).
- **SentencePiece** where GGUF indicates SP model blob.
- Normalizer flags must match HF (NFC, pre-tokenizer regex for GPT/Qwen style).

### 6.2 Chat templates

- Implement a **Jinja subset** sufficient for Llama3 / ChatML / Qwen / Anthropic-style templates: conditionals, loops over messages, filters used in common templates, variables like `enable_thinking` (Bonsai).
- Fallback: hand-written adapters per family.
- Tool-call message roles must round-trip with API layer.

### 6.3 Streaming detokenization

- Incremental UTF-8 safe decode: hold incomplete byte sequences; never emit replacement chars spuriously.
- Handle special tokens as control events (not raw text) for SSE `tool_calls` / thinking channels later.

### 6.4 Parity tests

- Encode/decode identity on multilingual corpora.
- Bit-identical token ids vs `tokenizers` (HF) for Bonsai’s `tokenizer.json` on a fixture list.
- GGUF tokenizer vs llama.cpp `tokenize` on shared GGUF files.

---

## 7. HTTP server and API compatibility

### 7.1 Server stack

- Prefer **`std.http`** on Zig 0.15+ if mature enough for concurrent streaming; otherwise evaluate a thin maintained Zig HTTP lib (decision gate in Stage 1).
- One process, multi-threaded accept + async-friendly per-connection state (or thread-per-conn initially).
- TLS: terminate externally (Caddy/nginx) in MVP; optional `std.crypto` TLS later.

### 7.2 OpenAI-compatible endpoints

| Method | Path | Priority |
|--------|------|----------|
| POST | `/v1/chat/completions` | P0 (stream + non-stream) |
| POST | `/v1/completions` | P0 |
| GET | `/v1/models` | P0 |
| GET | `/v1/models/{id}` | P1 |
| POST | `/v1/embeddings` | P2 optional |
| POST | `/v1/responses` | out of scope initially |

Support: `messages`, `temperature`, `top_p`, `max_tokens` / `max_completion_tokens`, `stop`, `stream`, `stream_options.include_usage`, `tools` / `tool_choice`, `logprobs`, `seed`, `user`.

SSE chunk shape: `data: {…}\n\n` with `choices[].delta`, finish `data: [DONE]\n\n`.

### 7.3 Anthropic-compatible endpoints

| Method | Path | Priority |
|--------|------|----------|
| POST | `/v1/messages` | P0 |
| GET | `/v1/models` (if exposing Anthropic-style list) | P1 |
| POST | `/v1/messages/count_tokens` | P2 |

Support: `model`, `messages`, `system`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream`, `tools`, `tool_choice`.

SSE: Anthropic event types (`message_start`, `content_block_delta`, `message_delta`, `message_stop`, …).

### 7.4 Mapping layer

- Normalize both APIs into an internal `CompletionRequest` / `CompletionEvent` IR.
- Map tool schemas both ways; validate JSON arguments when emitting tool calls.
- Usage: `prompt_tokens`, `completion_tokens`, Anthropic `input_tokens` / `output_tokens`.

### 7.5 Cross-cutting HTTP concerns

- **Auth**: `Authorization: Bearer <api_key>` (OpenAI style) and `x-api-key` (Anthropic); keys from config; multi-key list.
- **CORS**: configurable origins for browser clients.
- **Errors**: JSON error bodies approximating each vendor’s schema; proper HTTP status codes.
- **Concurrency**: global semaphore `max_inflight`; 429 when saturated.
- **Cancellation**: client disconnect aborts sequence.
- **Request size limits** and timeouts in config.

---

## 8. Configuration and endpoint URLs

### 8.1 Format

Support **TOML** first (human-friendly), optional JSON/ZON parity. Schema version field.

### 8.2 Example config (illustrative)

```toml
schema_version = 1

[server]
listen = "127.0.0.1:8080"
# Public URLs advertised to clients (may differ from listen when behind a proxy)
openai_base_url = "http://127.0.0.1:8080/v1"
anthropic_base_url = "http://127.0.0.1:8080/v1"
cors_origins = ["*"]
api_keys = ["dev-key-change-me"]
max_inflight = 16
request_timeout_s = 600

[runtime]
n_threads = 0          # 0 = auto (logical CPUs)
n_batch = 512
max_sequences = 8
kv_page_tokens = 32
max_kv_bytes = "8GiB"
backend = "cpu"        # cpu | metal | cuda | vulkan

[model.bonsai]
# Reference weights found on this Mac (MLX 2-bit ternary safetensors; text-only serve later)
path = "/Users/listepo/.lmstudio/models/prism-ml/Ternary-Bonsai-27B-mlx-2bit"
format = "safetensors" # safetensors | gguf
arch = "qwen3_5"       # registry key; hybrid attn = future
dtype_prefer = "bf16"
default = false         # not the stage-0 default until hybrid+ternary land

[model.qwen25_gguf]
path = "/path/to/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
format = "gguf"
arch = "qwen2"
default = true

[sampling]
temperature = 0.7
top_k = 20
top_p = 0.95
seed = 0

[log]
level = "info"
metrics_listen = "127.0.0.1:9090"
```

### 8.3 Startup banner

On `serve`, print:

```text
OpenAI  base URL:  http://127.0.0.1:8080/v1
Anthropic base URL: http://127.0.0.1:8080/v1
Chat completions:  POST /v1/chat/completions
Messages:          POST /v1/messages
Models:            GET  /v1/models
```

`GET /v1/models` includes `id`, ownership, and the same base URL hints in a vendor-neutral extension field if useful (document as non-standard).

---

## 9. Tests

Dedicated testing strategy (unit + integration + golden + fuzz + SDK conformance).

### 9.1 Unit tests — weight loading

- GGUF header/metadata parse on fixture files (tiny synthetic + real small GGUF).
- Safetensors header parse; offset bounds; dtype mapping.
- Load Bonsai directory **read-only**: parse `config.json`, open `model.safetensors` header, enumerate tensor names/shapes without full materialization.
- Reject truncated / truncated-header / wrong-magic files.
- mmap unmap / double-close safety.

### 9.2 Unit tests — matmul / tensor ops

- Reference matmul vs naive fp64 for random small matrices.
- SIMD kernel vs scalar reference.
- Quantized dot (Q4_0, Q4_K, Q8_0) vs dequant-then-dot reference.
- RMSNorm, Softmax, RoPE numeric tolerances.
- Threaded matmul == single-thread result.

### 9.3 Unit tests — KV cache

- Page allocate / free / reuse.
- Prefix-cache hit sharing pages across sequences.
- Eviction under `max_kv_bytes`.
- Correct K/V gather for GQA layouts.

### 9.4 Unit tests — sampling

- Greedy determinism.
- Temperature / top-k / top-p / min-p statistical smoke (fixed seed).
- Repetition penalty monotonicity on repeated token.
- Stop sequence truncation at token and string boundaries.
- Logprobs ordering.

### 9.5 Unit tests — tokenizer / template

- Bonsai `tokenizer.json` parity vs HF `tokenizers` on fixtures.
- Streaming detokenizer UTF-8 edge cases (emoji, CJK, split codepoints).
- Chat template render for system/user/assistant/tool messages.

### 9.6 Integration tests — OpenAI API

- `POST /v1/chat/completions` non-stream JSON schema.
- Streaming SSE: deltas + `[DONE]`; `include_usage`.
- `/v1/completions`, `/v1/models`.
- Tool call round-trip (`tools` → assistant `tool_calls` → follow-up).
- Auth success/failure; CORS preflight.
- Cancel mid-stream (disconnect).

### 9.7 Integration tests — Anthropic API

- `POST /v1/messages` non-stream.
- Streaming event sequence validity.
- `system` as string vs blocks; `stop_sequences`.
- Tool use blocks encode/decode.
- `x-api-key` auth.

### 9.8 Golden / parity

- Script `scripts/gen_golden_logits.py` using HF Transformers (fp16) and/or llama.cpp for GGUF.
- Compare first N prefill logits (cosine + max abs error thresholds).
- Decoder teacher-forced token agreement for T steps under greedy.

### 9.9 Fuzzing

- HTTP request fuzzer (malformed JSON, huge messages, weird headers).
- GGUF/safetensors random truncation fuzzer (must not crash / UB).
- Tokenizer fuzz on random bytes.

### 9.10 CI

- Zig fmt + build + unit tests on macOS (aarch64) and Linux (x86_64) runners.
- Integration tests with a **tiny random or 100M-class** model artifact cached in CI (not Bonsai 27B).
- Optional nightly: larger model parity job.
- Python SDK conformance jobs install official `openai` and `anthropic` packages and hit a spawned server.

---

## 10. Benchmarks

| Bench | Metrics |
|-------|---------|
| Kernel micro | GFLOPS / tokens-equivalent for matmul & quant dots |
| Prefill | tokens/s for prompt lengths 128 / 1K / 4K / 8K |
| Decode | tokens/s steady-state, batch 1 and batch N |
| TTFT | time to first token under 1 / N concurrent clients |
| Load | p50/p95 latency, throughput, error rate via `serve_load` |
| Memory | RSS / KV bytes vs sequences |

Compare against llama.cpp on same machine/quant for honesty. Publish a simple markdown table in CI artifacts.

---

## 11. Implementation stages

### Stage 0 — Skeleton (1–2 weeks)

**Deliverables**

- `build.zig`, CLI `serve` stub, config load (TOML), logging.
- HTTP hello + `GET /v1/models` returning configured model ids and printed base URLs.
- Repo layout + CI fmt/build.

**Exit criteria**

- Binary starts, prints OpenAI/Anthropic base URLs, passes auth middleware smoke test.

### Stage 1 — Minimal prototype (CPU, single model)

**Deliverables**

- safetensors **or** GGUF fp16/fp32 load for **one** dense Llama/Qwen.
- Forward prefill+decode single sequence; greedy only.
- BPE/SP tokenize + simple ChatML/Llama3 template.
- `POST /v1/chat/completions` **non-streaming** OpenAI path.
- Unit tests: matmul vs reference; tokenizer smoke.

**Exit criteria**

- Greedy completion matches HF/llama.cpp on ≥3 fixed prompts (exact tokens or agreed logit tolerance).
- No streaming/Anthropic/quant required yet.

### Stage 2 — MVP API

**Deliverables**

- SSE streaming (OpenAI + Anthropic `/v1/messages`).
- Temperature, top-k/top-p, stops, usage counts.
- API key auth, CORS, cancel on disconnect.
- KV cache (non-paged OK), multi-sequence without continuous batching.
- SDK conformance scripts green on smoke suite.

**Exit criteria**

- Official OpenAI + Anthropic SDKs stream a short chat successfully.
- Integration tests in CI with tiny model.

### Stage 3 — Quantization + performance

**Deliverables**

- GGUF Q8_0, Q4_0, Q4_K encode path in kernels.
- Threaded tiled matmul; SIMD tuning on Apple Silicon.
- Paged KV + prefix caching.
- Benchmarks vs llama.cpp; document gap.

**Exit criteria**

- Q4_K decode tokens/s within a defined band of llama.cpp on same model (target TBD after first numbers; track, don’t fantasy-promise).
- Memory limits enforced.

### Stage 4 — Production hardening

**Deliverables**

- Continuous batching scheduler.
- Tool/function calling both APIs.
- Metrics (Prometheus or JSON `/metrics`): TTFT, tokens/s, queue depth, KV usage.
- Structured errors, graceful shutdown, config hot-reload optional.
- Packaging: release tarballs; optional Homebrew formula later.
- Optional Metal backend prototype.

**Exit criteria**

- Load test: N concurrent streams stable for 30+ minutes.
- Tool-call demo app works against both APIs.
- Runbook + example config committed.

### Stage 5 — Extended models (Bonsai path)

**Deliverables**

- Qwen3.5 hybrid attention support.
- MLX-style 2-bit / ternary weight unpack + kernels **or** ingest GGUF Bonsai when downloaded.
- Optional vision tower (separate milestone).

**Exit criteria**

- Serve Bonsai text-only from the known safetensors path (or GGUF equivalent) with greedy + stream; quality smoke vs LM Studio on shared prompts.

---

## 12. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| `std.http` gaps for SSE / concurrency | Schedule slip | Spike in Stage 0; keep lib escape hatch |
| Numeric drift vs llama.cpp / HF | “Wrong” model feel | Golden logits early; fp32 accumulators |
| Underestimating quant kernel work | Slow MVP | Ship fp16 first; quant as Stage 3 |
| Bonsai hybrid + ternary complexity | Distracts from API goals | Keep as Stage 5; use simpler GGUF default |
| Jinja template incompatibilities | Chat format bugs | Subset + golden renders; per-family fallbacks |
| Tool-calling schema quirks across vendors | Client breaks | IR + extensive SDK tests |
| GPU backend sprawl | Maintenance sink | CPU-first; Metal only after CPU competitive |
| Workspace monorepo noise | PR conflicts | Dedicated repo when coding starts |

---

## 13. Open questions

1. **Project home**: new dedicated GitHub repo vs subdirectory under `listepo/workspace`? (This plan PR assumes workspace only as the plan’s landing place because `listepo/apps` / `pyrlyn/apps` remotes do not exist.)
2. **Default model for CI**: which small GGUF artifact to vendor or cache?
3. **HTTP library decision**: stick to `std.http` or adopt `http.zig` / similar after Stage 0 spike?
4. **License** for the engine (MIT / Apache-2.0) and redistrib of tokenizer fixtures.
5. **Bonsai serving priority**: wait for official GGUF (`lmstudio-community/Bonsai-27B-GGUF`) vs investing in ternary MLX unpack?
6. **Embeddings endpoint**: implement via mean-pool of hidden states or defer forever?
7. **Thinking / reasoning channels** (Bonsai `enable_thinking`): expose as Anthropic-style thinking blocks or OpenAI-compatible separate field?
8. **Multi-model in one process**: hard requirement for v1 or single-model-per-process first?

---

## 14. Near-term next actions (when implementation is approved)

1. Spike: Zig 0.17 `std.http` SSE streaming demo.
2. Spike: mmap GGUF Q4_K GEMV kernel vs llama.cpp on one layer.
3. Add tiny fixture model + golden logit script.
4. Create dedicated repo (if agreed) and move this plan to `docs/plan.md`.
5. Stage 0 skeleton PR.

---

## Appendix A — Internal IR (sketch)

```text
CompletionRequest {
  model_id, messages[], tools[], sampling, max_tokens,
  stream, stop[], seed?, cancel: *AtomicFlag
}

CompletionEvent =
  | RoleAssistant
  | TextDelta(bytes)
  | ToolCallDelta({id, name, args_json_delta})
  | Usage({prompt, completion})
  | Finished({reason})
  | Error({code, message})
```

## Appendix B — Error code mapping (sketch)

| Internal | OpenAI-ish | Anthropic-ish | HTTP |
|----------|------------|---------------|------|
| Auth | invalid_api_key | authentication_error | 401 |
| Not found model | model_not_found | not_found_error | 404 |
| Context overflow | context_length_exceeded | invalid_request_error | 400 |
| Saturated | rate_limit_exceeded | rate_limit_error | 429 |
| Cancel | … | … | connection close |
| Internal | server_error | api_error | 500 |

---

*End of plan.*
