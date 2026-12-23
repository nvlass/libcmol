# libcmol

Minimal, embeddable C inference library for small language models: SmolLM2 (135M, 360M, 1.7B), [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) and Qwen3.

## Goals

- Single-header release artifact — drop `cmol.h` into any C project
- Zero allocations after `cmol_load()` — fully arena-based
- GGUF model format — compatible with the broader llama.cpp ecosystem
- Runs on x86-64 (AVX2/AVX-512), ARM (NEON), and ARMv6 (Raspberry Pi Zero W — scalar)
- Thread-safe: shared weights, per-session KV cache, mutex session pool

## Quick start (REPL in ~10 lines)

```c
#define CMOL_IMPLEMENTATION
#include "cmol.h"

static int print_token(const char *p, size_t n, int eos, void *_) {
    if (!eos) fwrite(p, 1, n, stdout);
    return 0;
}

int main(void) {
    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cmol_model_t *m = cmol_load("smollm3.gguf", &cfg, NULL);
    cmol_session_t *s = cmol_session_acquire(m);
    cmol_gen_params_t p = CMOL_DEFAULT_PARAMS;
    char line[512];
    while (fgets(line, sizeof line, stdin))
        cmol_generate(s, line, &p, print_token, NULL);
    cmol_session_release(s);
    cmol_free(m);
}
```

No callbacks, or something else to do between tokens (a game loop, a scheduler, bindings from another language)? Take one step at a time:

```c
int32_t tok;
int r;
cmol_begin(s, line, &p);
while ((r = cmol_step(s, &tok)) > 0)          /* at most one model pass per call */
    if (r == CMOL_STEP_TOKEN) fputs(cmol_decode_token(m, tok), stdout);
```

`cmol_session_pos()` and `cmol_session_rewind()` go back to an earlier point, so a long system prompt is only read once.

## Building

```sh
make debug     # debug build with ASAN/UBSAN
make release   # optimised build + static library (build/libcmol.a)
make shared    # shared library, for loading from other languages
make test      # build and run all tests
make amalgamate # generate single-header cmol_amalgam.h
```

The fastest kernel for the CPU is picked automatically. When compiling the single header yourself on 32-bit Raspberry Pi OS, add `-march=native`: the compiler targets the original Pi by default, which leaves out NEON on newer boards.

## Embedding

From another makefile, include `cmol.mk`:

```make
CMOL_ROOT := third_party/libcmol
include $(CMOL_ROOT)/cmol.mk
# compile $(CMOL_SRCS) with $(CMOL_CFLAGS), link with $(CMOL_LIBS)
```

Files, threads and the clock can each be switched off (`CMOL_FILES=0`, `CMOL_THREADS=0`, `CMOL_CLOCK=0`), or all at once with `CMOL_PLATFORM=none`. With the single header, define `CMOL_NO_FILES`, `CMOL_NO_THREADS` and `CMOL_NO_CLOCK` instead.

`cmol_load_buffer()` loads a model that is already in memory, and can work entirely in memory you supply. [examples/baremetal](examples/baremetal) uses it to run a model on RISC-V with no operating system.

## Status

Under active development. See [PLAN.md](PLAN.md) for the implementation roadmap.
