# libcmol — Development Guide for Claude Code

Minimal embeddable C99 inference library for SmolLM2/SmolLM3 (135M, 360M, 1.7B).
Zero allocations after `cmol_load()`. Single-header release via `make amalgamate`.

## Build & Test

```sh
make debug           # ASAN+UBSAN debug object → build/cmol_d.o
make release         # Optimised static library → build/libcmol.a
make test            # Run all tests (links each test against cmol_t.o: -O2 + ASAN/UBSAN)
make compdb          # Regenerate compile_commands.json for clangd
make shared          # build/libcmol.dylib or .so
make amalgamate      # Generate cmol_amalgam.h single-header

# Fetch model files (requires curl, wget, or pip install huggingface_hub)
make fetch-smol2-135m        # ~90 MB  Q4_K_M — fits RPi Zero W
make fetch-smol2-360m        # ~230 MB Q4_K_M
make fetch-smol2-1.7b        # ~1.1 GB Q4_K_M
make fetch-smol3-3b          # ~1.9 GB Q4_K_M  (NoPE)
make fetch-qwen3-0.6b        # ~480 MB Q4_K_M  (thinking + tool calls)
make fetch-qwen3-1.7b        # ~1.3 GB Q4_K_M  (best at choosing tools)
make fetch-granite4-350m     # ~240 MB Q4_K_M  (tool calls, weak at choosing)
make fetch-smol2-1.7b QUANT=Q8_0   # override quantisation level

# Does a model pick the right tool?  (needs `make shared`)
python3 eval/run.py models/Qwen_Qwen3-0.6B-Q4_K_M.gguf --suite eval/home-explained.json --think 0 60

# Run live GGUF integration tests
CMOL_TEST_GGUF=models/SmolLM2-135M-Instruct-Q4_K_M.gguf make test
```

## Unity Build Order (CRITICAL)

`src/cmol.c` includes implementation files in this exact order:

```
platform.c → arena.c → gguf.c → tokenizer.c → quant.c
           → model.c → attn.c → sampler.c → grammar.c → api.c → save.c → threads.c → chat.c
```

`model.c` **MUST** precede `attn.c`: `attn.c` calls static helpers defined in `model.c`
(`cmol__find_blk`, `cmol__row_bytes`, `cmol_rms_norm`, `cmol_rope_apply`, `cmol_softmax`).

## Phase Status

| Phase | Status | Content |
|-------|--------|---------|
| 0  | ✅ Done    | Project skeleton, Makefile, public API (`include/cmol.h`) |
| 1  | ✅ Done    | `platform.c` (POSIX mmap, CPUID/NEON detection), `arena.c` |
| 2  | ✅ Done    | `gguf.c` (KV metadata, tensor descriptors, BPE tokenizer parsing) |
| 3  | ✅ Done    | `tokenizer.c` (SentencePiece BPE encode/decode, byte tokens) |
| 4  | ✅ Done    | `quant.c` (Q8\_0, Q4\_K, Q6\_K dequant + matmul, AVX2/AVX-512/NEON/scalar) |
| 5  | ✅ Done    | `model.c` + `attn.c` (RMSNorm, RoPE, GQA, SwiGLU, KV cache, NoPE, QK-norm) |
| 6  | ✅ Done    | `sampler.c` (xoshiro256\*\*, greedy, temperature, top-k, top-p) |
| 7  | ✅ Done    | `api.c`: `cmol_load()`, `cmol_free()`, `cmol_generate()` |
| 8  | ✅ Done    | `tests/test_generate.c` (41 unit tests + live tests); `tests/test_threads.c` (7 tests) |
| 9  | ✅ Done    | `examples/` (`repl.c`, `oneshot.c`) compile and run correctly |
| 10 | ✅ Done    | `tools/amalgamate.py` → `cmol_amalgam.h` single-header release |

**Test counts:** `test_gguf`=47, `test_tokenizer`=39, `test_quant`=38, `test_model`=27, `test_sampler`=36, `test_generate`=41, `test_threads`=7 → **235 total**

Run all: `make test`

## Key Architecture

### Tensor Naming (matches llama.cpp GGUF output)

```
token_embd.weight          output_norm.weight         output.weight
blk.{i}.attn_norm.weight   blk.{i}.ffn_norm.weight
blk.{i}.attn_q.weight      blk.{i}.attn_k.weight      blk.{i}.attn_v.weight
blk.{i}.attn_output.weight
blk.{i}.attn_q_norm.weight blk.{i}.attn_k_norm.weight  (SmolLM3 only, optional)
blk.{i}.ffn_gate.weight    blk.{i}.ffn_up.weight      blk.{i}.ffn_down.weight
```

GGUF shape convention: `shape[0]` = `in_features` (innermost/fastest); `shape[1]` = `out_features`.
Row `i` starts at byte offset: `i * row_bytes(in_features, dtype)`.

### Scratch Buffer (`session->scratch`)

Size: `cmol_scratch_floats()`; layout: comment at the top of `model.c`.

`q[n_heads*d_head]` may be wider than `d_model` (Qwen3). Each head's attention output
overwrites its query, so `q` ends up as the input to the `wo` projection.

### KV Cache

`k` and `v` are flat `float` arrays shared across all sessions per model:

```
index = ((layer * n_kv_heads + h_kv) * max_tokens + pos) * d_head      (cmol_kv_at)
```

### SIMD Dispatch

`cmol_kernels_select()` called once in `cmol_load()`; sets `kn->matmul` function pointer.
Priority: `avx512f` > `avx2` > `neon-dotprod` > `neon` > `int`.
`int` is portable C integer code (ARMv6, RISC-V, WASM, old x86); on ARMv6 it uses SMLAD and is
named `int-smlad`. `cmol_matmul_scalar` is the float reference for tests and is never selected
(`int` calls it for F32/F16 and n > 1).
NEON quantised matmul (n=1) quantises the activation to int8 and uses integer dot products
like llama.cpp, as does `int`, so their output differs slightly from the float
scalar/AVX kernels.
`neon-dotprod` (SDOT: Apple Silicon, RPi 5) and `neon` (RPi 3/4) agree up to float rounding.
Each kernel uses `__attribute__((target(...)))` — no global `-march` required at compile time.

### Reading prompts four tokens at a time

- `kn->matmul4`: four activations share the unpacking of the weights. More at once gains nothing on an
  M1. NULL where it doesn't pay (x86, portable `int`); then `prefill_chunk` becomes 1
- Row functions have one body for N = 1 and 4 (macro in NEON, `INT_ROW` inline for `int`), so results are
  identical (except rounding for rows > `NEON_CHUNK4`/`INT_CHUNK4`, split into more passes). Change both at once, and time N = 1 too: that is the reply speed
- `cmol_matmul_tokens()` stores tokens one after the other, unlike `matmul`'s `n` (columns)
- Tokens of a batch write all their K/V first; each then attends only up to its own position

### Several cores

- `cmol_run_split()` runs a task once per core through `cfg.parallel`; `kn->cores` is set per pass in `model_run()`
  (`prompt_cores`, or `reply_cores` when logits are wanted). `threads.c` is one possible `parallel`, public API only
- Split: rows of each matmul (`cmol_matmul_rows()`, multiples of `CMOL_ROW_UNIT`), query heads in attention.
  Shares must not change any result; `test_threads` compares saved sessions bit for bit
- Attention walks the positions in blocks of `CMOL_ATTN_BLOCK` for all tokens and query heads of one KV head
  (`heads_share()`): a Pi 4 has 1 MB of cache for four cores and is limited by RAM reads. An M1 hides such problems
- Every split costs a hand-over, so put neighbouring steps in one task (`qkv_share`, `ffn_share`)
- A new field in `cmol_config_t` also goes into `bindings/python/cmol.py` and the Python example in the guide:
  a shorter struct there makes the library read past its end

### SmolLM3 Features

- **NoPE**: `no_rope_layer_interval > 0` → skip RoPE when `(layer+1) % interval == 0`;
  defaults to 4 for `smollm3` (not recorded in GGUF files, hardcoded in llama.cpp too)
- **Supported models**: `cmol_gguf_check_supported()` rejects anything the forward pass would get
  wrong with `CMOL_ERR_UNSUPPORTED`; extend its allowlists when adding an architecture or tensor
- **QK-norm**: `blk.{i}.attn_q_norm.weight` / `attn_k_norm.weight`, shape `[d_head]`,
  applied per-head with shared weight; absent → silently skipped (SmolLM2 compatible)
- **YARN**: `yarn_factor_x100` parsed and stored in `hparams`; not yet applied in RoPE (deferred to Phase 7)

### Qwen3 Features

- **RoPE**: `hparams.rope_split` → pairs `(i, i + d_head/2)` instead of `(2i, 2i+1)`
- **Head size**: from `attention.key_length`; not `d_model / n_heads`
- **QK-norm**: same code path as described above

### Granite 4.0 Features

- **Multipliers**: `embd_scale`, `residual_scale`, `attn_scale` (replaces `1/sqrt(d_head)`),
  `logit_scale` (divides); 0 = absent
- **KV heads**: `head_count_kv` is an array, one per layer. `read_uniform()` accepts it only if all
  layers agree; the hybrid ("H") models differ and are rejected, as are their Mamba tensors

### Tokenizer

`tokenizer.ggml.pre` selects a word-splitting rule (`CMOL_PRE_*`, `pretok_len()`), checked
against llama.cpp's `/tokenize`. Unknown values fall back to the llama3 rule. ASCII is exact;
non-ASCII character classes are approximate.

Stop tokens (`tok->stop_ids`): `eos_token_id`, `eot_token_id`, `eom_token_id` plus known names
among special tokens (`find_stop_tokens()`). Add a new family's end-of-turn token there.

### Quantised Block Sizes

| Type  | Bytes/block | Values/block | Layout |
|-------|-------------|--------------|--------|
| Q8\_0  | 34          | 32           | `uint16_t d` + `int8_t qs[32]` |
| Q4\_K  | 144         | 256          | `uint16_t d, dmin` + `uint8_t scales[12]` + `uint8_t qs[128]` |
| Q6\_K  | 210         | 256          | `uint8_t ql[128]` + `uint8_t qh[64]` + `int8_t scales[16]` + `uint16_t d` |

Q4\_K scale extraction: `q4k_get_scale_min(j, scales, &sc, &mn)` — 6-bit packed, matches llama.cpp `get_scale_min_k4()`.
Q6\_K value reconstruction: `lo | (hi << 4) - 32`, range `[-32, 31]`.

### Sampler

- `CMOL_TOPK_BUF = 512` — stack-allocated min-heap; `top_k > 512` is silently clamped
- `top_p` is applied **after** `top_k` — nucleus may be smaller than `top_k`
- `seed=0` → non-deterministic: `time(NULL) ^ ++counter * constant ^ (uintptr_t)state`
- `!rng_state` → deterministic top-1 fallback (no sampling)

## Phases 7–10 — Completed

Loading (`api.c`): `cmol_load()` (mmap) and `cmol_load_buffer()` (caller's memory) both go through `load()`:
1. `plan_load()`: `cmol_gguf_peek()` + config defaults → size of the one work block
2. Work block: `malloc`, or the caller's (`arena_buf == NULL`). Model struct first, arena after it
3. `init_model()`: parse → check supported → tokenizer tables → sessions → kernels → mutex

### Embedding switches

`cmol.mk` is the single source of build flags (our Makefile includes it). `CMOL_NO_FILES`,
`CMOL_NO_THREADS`, `CMOL_NO_CLOCK` remove mmap, pthread and `time()`. Keep OS calls inside
`platform.*` or behind one of these, and check with `make -C examples/baremetal run`
(RISC-V, no OS; needs riscv64-elf-gcc, picolibc, QEMU).

Generation: `cmol_generate()` is a loop over `cmol_begin()` + `cmol_step()`; state is in `session->gen`.
1. `cmol_begin()`: encode the prompt → `session->token_buf`, copy params, seed RNG and repeat window. No inference. Prompt too long → `CMOL_ERR_CTX_FULL`
2. `cmol_step()`: at most one forward pass. Prompt tokens use `cmol_model_prefill()` (no logits, up to `prefill_chunk` at once) except the last; then forward the pending token and sample the next
3. Done on a stop token, `max_new_tokens` (0 = read the prompt only) or full context
- `gen.pending`: sampled and returned, but not in the KV cache yet. After a cut-short reply the next `cmol_begin()` puts it in front of the prompt. Stop tokens never become pending; `cmol_format_chatml_turn()` writes `<|im_end|>`
- `cmol_session_rewind()` lowers `kvcache.n_tokens`, ends the run and drops `pending`

### Grammars (`grammar.c`)

- Compiled into the caller's buffer; matching works on UTF-8 bytes with a set of stacks (`cmol_grammar_state_t`)
- Special tokens match only quoted text, never a `[class]`, so `<|im_end|>` can't appear inside a JSON string
- `gen_sample_allowed()` (`api.c`) tries the best tokens first and checks the whole vocabulary last
- `cmol_chat_call_grammar()` wraps the caller's `root` with the optional end marker and is only in force inside a call
- A grammar in force is session state: reset, rewind and load must end it

### Saved sessions (`save.c`)

- Raise `SAVE_VERSION` when the file format changes **or when the forward pass computes different
  keys/values** (a bug fix, not rounding): old files would load and be wrong
- `model_fingerprint()` samples every tensor; new per-session state that outlives a run must be saved too
- `chat.c` has its own header in front of the session, with its own version

### Chat module (`cmol_chat.h`, `chat.c`)

- Uses only the public API; `make test` compiles it alone. `CMOL_CHAT=0` / `CMOL_NO_CHAT` leaves it out
- Formats are data (`cmol_chat_format_t`); a new field also goes in `format_fields[]` (get/set by name for bindings). Check a new one against the `tokenizer.chat_template` in the GGUF
- Models may spell markers with ordinary tokens (`<`, `tool`, `_call`, `>`): match text, not token ids
- A tool call is collected at the end of the prompt buffer (`prompt.cap` shrinks) so results can be queued meanwhile
- Models also forget markers: `<tool>` for `<tool_call>` (`call_slip`), a bare `{"name":`
  (`call_bare`, only when the chat has tools), or no closing marker (`finish_open_call()`)
- The repeat penalty skips special tokens, or tool-call markers get spelled out
- Live tests need prompts with a clear winner: near ties flip between builds (rounding, int8 activations)
- User docs: `docs/GUIDE.md`; run its code blocks after changing the API

Arena size per session:
- KV cache: `2 × n_layers × max_ctx × n_kv_heads × d_head × 4` bytes
- Scratch: `cmol_scratch_floats() × 4` bytes (grows with `prefill_chunk`)
- Token buf: `max_ctx × 4` bytes

## Design Constraints

- **C99 only**: `-std=c99 -Wall -Wextra -Wpedantic`; no C11/C23 features, no VLAs
- **Zero-alloc after load**: everything lives in the single arena from `cmol_load()`
- **Thread safety**: sessions protected by `pool_lock` mutex; `cmol_load()` is single-threaded
- **Concurrent load**: `qsort` globals in `tokenizer.c` / `gguf.c` are NOT thread-safe for concurrent `cmol_load()` calls — document in API
- **Max sessions**: 32 (pool bitmask fits `uint32_t`; set by `cmol_config_t.max_sessions`)
- **Linux `-lm`**: add to `LDFLAGS` in Makefile (needed for `sqrtf`, `expf`, etc.)
- **Windows mmap**: stub in `platform.c` (`CreateFileMapping`/`MapViewOfFile`); implement when targeting Windows
- **`models/` gitignored**: re-download with `make fetch-*`; `clean` target intentionally leaves models intact
