# libcmol

Minimal, embeddable C inference library for small language models: SmolLM2 (135M, 360M, 1.7B), [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), Qwen3 and Granite 4.0 (without Mamba layers).

## Goals

- Single-header release artifact — drop `cmol.h` into any C project
- Zero allocations after `cmol_load()` — fully arena-based
- Reads prompts four tokens at a time on ARM
- Grammars (GBNF): replies and tool calls that are always in the right form
- Saved sessions: read a long system prompt once, load it in a fraction of a second afterwards
- GGUF model format — compatible with the broader llama.cpp ecosystem
- Runs on x86-64 (AVX2/AVX-512), ARM (NEON), and ARMv6 (Raspberry Pi Zero W — scalar)
- Thread-safe: shared weights, per-session KV cache, mutex session pool
- One core by default, several if you want: with the thread pool in `cmol_threads.h`, or your own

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

## Chat, tools and thinking

`cmol_chat.h` writes prompts in the model's own format and splits the reply into text, thoughts and tool calls:

```c
cmol_chat_system(&chat, "You are a grumpy miller.", tools);
cmol_chat_user(&chat, "Do you have any flour?");
cmol_chat_begin(&chat, &params);
while (cmol_chat_step(&chat, &piece) > 0) {
    if (piece.kind == CMOL_PIECE_TEXT) fputs(piece.text, stdout);
    if (piece.kind == CMOL_PIECE_CALL) cmol_chat_tool_result(&chat, run_tool(piece.text));
}
```

Prefer to parse the stream or write the prompts yourself? Each part can be used alone, or not at all.

**[docs/GUIDE.md](docs/GUIDE.md) is the tutorial**: conversations, tools, controlling thinking, rewinding, raw streams, Python, embedding.

## Building

```sh
make debug     # debug build with ASAN/UBSAN
make release   # optimised build + static library (build/libcmol.a)
make shared    # shared library, for loading from other languages
make test      # build and run all tests
make amalgamate # generate single-header cmol_amalgam.h
```

To measure the speed on your machine: `make examples`, then `build/examples/bench model.gguf`. It takes a few minutes on a Raspberry Pi Zero.

The fastest kernel for the CPU is picked automatically. When compiling the single header yourself on 32-bit Raspberry Pi OS, add `-march=native`: the compiler targets the original Pi by default, which leaves out NEON on newer boards.

## Embedding

From another makefile, include `cmol.mk`:

```make
CMOL_ROOT := third_party/libcmol
include $(CMOL_ROOT)/cmol.mk
# compile $(CMOL_SRCS) with $(CMOL_CFLAGS), link with $(CMOL_LIBS)
```

Files, threads and the clock can each be switched off (`CMOL_FILES=0`, `CMOL_THREADS=0`, `CMOL_CLOCK=0`), or all at once with `CMOL_PLATFORM=none`. `CMOL_CHAT=0` leaves out the chat module. With the single header, define `CMOL_NO_FILES`, `CMOL_NO_THREADS`, `CMOL_NO_CLOCK` and `CMOL_NO_CHAT` instead.

`cmol_load_buffer()` loads a model that is already in memory, and can work entirely in memory you supply. [examples/baremetal](examples/baremetal) uses it to run a model on RISC-V with no operating system.

## Status

Under active development. See [PLAN.md](PLAN.md) for the implementation roadmap.
