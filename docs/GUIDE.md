# libcmol guide

How to hold a conversation with a small model, give it tools, and control how it thinks. Every example here is a complete program unless it says otherwise.

- [Setup](#setup)
- [Which level do I need?](#which-level-do-i-need)
- [What libcmol does, and what is up to you](#what-libcmol-does-and-what-is-up-to-you)
- [Level 1: conversations](#level-1-conversations)
- [Tools](#tools)
- [Grammars: replies in a fixed form](#grammars-replies-in-a-fixed-form)
- [Thinking](#thinking)
- [Rewinding: one character, many visitors](#rewinding-one-character-many-visitors)
- [Saving: skip the reading after a restart](#saving-skip-the-reading-after-a-restart)
- [Level 2: only the parts you want](#level-2-only-the-parts-you-want)
- [Level 3: tokens in, tokens out](#level-3-tokens-in-tokens-out)
- [Changing the prompt wording](#changing-the-prompt-wording)
- [Python and other languages](#python-and-other-languages)
- [Embedding](#embedding)
- [When something goes wrong](#when-something-goes-wrong)

## Setup

```sh
make release shared
make fetch-smol2-135m    # ~90 MB, chat only
make fetch-qwen3-0.6b    # ~480 MB, tools and thinking
make fetch-qwen3-1.7b    # ~1.3 GB, the same but better at choosing tools
```

Compile a program against the static library:

```sh
cc -std=c99 -O2 -I include hello.c build/libcmol.a -lm -lpthread -o hello
```

Or copy `cmol_amalgam.h` into your project. It contains both headers and the implementation; define `CMOL_IMPLEMENTATION` before including it in exactly one file.

Which model for what:

| Model | Chat | Tools | Thinking |
|-------|------|-------|----------|
| SmolLM2-135M | yes, simple | no | no |
| Qwen3-0.6B, 1.7B | yes | yes | yes |
| Granite 4.0 350M | yes | yes, but often the wrong one | no |

These are tested with the chat module. Other models that use the same markers may work.

## Which level do I need?

| Level | You write | libcmol does |
|-------|-----------|--------------|
| 1. `cmol_chat_*` | messages, tools | prompt format, splitting the reply, thinking limit |
| 2. `cmol_prompt_*`, `cmol_split_*` | the loop, and whichever half you prefer | the other half |
| 3. `cmol_begin`, `cmol_step` | everything | tokens in, tokens out |

Start with level 1. The levels are layers over the same session, and level 1 reports each token as well as its text, so you can watch the raw stream without leaving it.

Levels 1 and 2 are in `cmol_chat.h`, which uses only the public functions of `cmol.h`. If it doesn't do what you need, copy `src/chat.c` and change it.

## What libcmol does, and what is up to you

libcmol runs a model and speaks its chat format. It doesn't act on anything.

| | libcmol | Your program |
|---|---------|--------------|
| Tools | describes them to the model, returns each call as text | checks the call, asks the user if it matters, runs it, sends the result |
| Conversation | remembers what was read | decides what to keep when the context is full |
| Saved sessions | writes and reads the state, refuses files that don't fit | file names, when to save, when a file is out of date |
| Time | one step per call | the loop, threads, when to stop |
| Text | keeps user text from posing as markers | everything else about safety and content |

A model's tool call is a suggestion. Small models pick wrong tools and act when nobody asked, so check the name and arguments against what you allow.

## Level 1: conversations

```c
#include <stdio.h>
#include "cmol.h"
#include "cmol_chat.h"

static void ask(cmol_chat_t *chat, const char *text) {
    cmol_gen_params_t params = CMOL_DEFAULT_PARAMS;
    cmol_chat_piece_t piece;
    cmol_err_t err;
    int r;

    err = cmol_chat_user(chat, text);
    if (err == CMOL_OK) err = cmol_chat_begin(chat, &params);
    if (err != CMOL_OK) { fprintf(stderr, "%s\n", cmol_strerror(err)); return; }

    while ((r = cmol_chat_step(chat, &piece)) > 0)
        if (piece.kind == CMOL_PIECE_TEXT) fputs(piece.text, stdout);
    if (r < 0) fprintf(stderr, "%s\n", cmol_strerror((cmol_err_t)r));
    printf("\n");
}

int main(int argc, char **argv) {
    static char buf[4096];
    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cmol_chat_t chat;
    cmol_err_t err;
    if (argc < 2) return 1;

    cfg.max_sessions = 1;
    cmol_model_t *m = cmol_load(argv[1], &cfg, &err);
    if (!m) { fprintf(stderr, "%s\n", cmol_strerror(err)); return 1; }
    cmol_session_t *s = cmol_session_acquire(m);

    err = cmol_chat_init(&chat, m, s, NULL, buf, sizeof buf);
    if (err != CMOL_OK) { fprintf(stderr, "%s\n", cmol_strerror(err)); return 1; }
    cmol_chat_system(&chat, "You are a friendly innkeeper.", NULL);
    ask(&chat, "Do you have a room?");
    ask(&chat, "How much is it?");

    cmol_session_release(s);
    cmol_free(m);
    return 0;
}
```

What happens:

1. `cmol_chat_init` recognises the format from the model's special tokens. Pass your own `cmol_chat_format_t` instead of `NULL` for a family it doesn't know, or to [change the wording](#changing-the-prompt-wording).
2. `cmol_chat_system` and `cmol_chat_user` only queue text in `buf`.
3. `cmol_chat_begin` hands the queue to the session. No inference yet.
4. Each `cmol_chat_step` does at most one pass through the model, so it fits in a game loop. It returns `CMOL_STEP_PROMPT` while reading, `CMOL_STEP_TOKEN` while replying, `CMOL_STEP_DONE` at the end, or a negative error.

The session remembers the conversation; send only what is new. `buf` must hold the longest batch of queued messages, not the whole conversation.

A piece may end in the middle of a UTF-8 character. That doesn't matter when writing to a file or terminal; collect the bytes first if you need valid strings.

## Tools

A tool is a description the model reads and a function you run. The model never runs anything itself: it writes a call, you decide what to do with it.

[examples/miller.c](../examples/miller.c) is a complete example, a miller who checks the stock and sells flour:

```sh
make examples
build/examples/miller models/Qwen_Qwen3-0.6B-Q4_K_M.gguf
```

The tool list has one JSON description per line and goes in with the system message. The loop, with `run_tool` being your function:

```c fragment
cmol_chat_think_limit(&chat, 60);
cmol_chat_system(&chat, "You are a miller. Use check_stock before saying what you have.", tools);
cmol_chat_user(&chat, "Do you have any flour?");
do {
    err = cmol_chat_begin(&chat, &params);
    if (err != CMOL_OK) break;
    while ((r = cmol_chat_step(&chat, &piece)) > 0) {
        if (piece.kind == CMOL_PIECE_TEXT) fputs(piece.text, stdout);
        if (piece.kind == CMOL_PIECE_CALL)
            cmol_chat_tool_result(&chat, run_tool(piece.text));
    }
} while (r == CMOL_STEP_DONE && cmol_chat_pending(&chat) && ++rounds < 4);
```

- A call arrives as one piece, normally `{"name": "check_stock", "arguments": {"item": "flour"}}`. Parse it with your JSON library.
- **Check every call.** Small models invent tools, items and numbers, and the JSON can be malformed. Return an error as the result, such as `{"error": "unknown item"}`, and the model can react to it.
- **A valid call can still be a wrong one.** In one of our runs the miller sold all his flour to a customer who had only asked whether he had any. Before a tool does something that matters, such as taking money, have your program ask the player.
- A result makes `cmol_chat_pending` true: the model has to read it before it can answer. Limit the rounds, because a model can go on calling.
- Small models sometimes forget a marker around a call. When the chat has tools, libcmol also accepts a reply that starts with `{"name":`, and a call that is never closed.
- One reply can contain several calls. Queue one result for each, in order.
- For a slow tool, finish the reply, do something else, and queue the result when it is ready.
- Set `params.repeat_penalty = 1.0f`. The default penalises names and punctuation that a call has to repeat.
- **Let the model think a little.** With thinking off, Qwen3-0.6B often makes up an answer instead of calling. Asked about the miller's stock in 30 ways (5 system messages, 6 questions, temperature 0), it called the tool this often:

  | Thinking limit | Calls | Tokens generated, average |
  |----------------|-------|---------------------------|
  | 0 | 6 of 30 | 20 |
  | 30 | 25 of 30 | 54 |
  | 60 | 29 of 30 | 83 |
  | 120 | 27 of 30 | 138 |

- Give every tool a `description`, and say in the system message when to use it. The one system message that worked without thinking was the detailed one in `miller.c`.

Text from users and tools can't pose as a system message: `<|im_end|>` in it becomes `< |im_end|>`. This doesn't stop a player from *persuading* the model, so keep the rules that matter in your tool code.

## Grammars: replies in a fixed form

A grammar limits what the model can write. It is checked while each token is chosen, so the result always has the right form. libcmol reads llama.cpp's GBNF notation:

```
root ::= "{\"mood\": \"" mood "\", \"gold\": " [0-9]{1,3} "}"
mood ::= "happy" | "grumpy" | "unknown"      # comments are fine
```

| Notation | Means |
|----------|-------|
| `"text"` | exactly this |
| `[a-z_]`, `[^"\n]`, `.` | one character of these, one except these, any |
| `x y`, `x \| y`, `( )` | one after the other, either, grouping |
| `x*`, `x+`, `x?`, `x{2}`, `x{2,}`, `x{0,5}` | repetition |
| `name ::= ...` | a rule; the reply has to match `root` |

Token references such as `<[1000]>` aren't supported. Write a special token as text in quotes: `"<think>"`.

### For tool calls

Small models sometimes invent tools or forget a bracket. Give the chat a grammar for one call, and this can't happen:

```c fragment
static const char calls[] =
    "root ::= \"{\\\"name\\\": \" (light | time) \"}\"\n"
    "light ::= \"\\\"set_light\\\", \\\"arguments\\\": {\\\"room\\\": \\\"\" room \"\\\", \\\"on\\\": \" bool \"}\"\n"
    "time ::= \"\\\"get_time\\\", \\\"arguments\\\": {}\"\n"
    "room ::= \"kitchen\" | \"office\"\n"
    "bool ::= \"true\" | \"false\"\n";
static char mem[8192], msg[100];              /* mem: as long as the chat */

if (cmol_chat_call_grammar(&chat, calls, mem, sizeof mem, msg, sizeof msg) != CMOL_OK)
    fprintf(stderr, "%s\n", msg);              /* "line 2: ::= expected" */
```

It only applies inside a call. Text, thoughts, and whether to call a tool at all remain the model's choice.

In Python you needn't write the grammar; it can be made from the tool descriptions:

```python fragment
chat = model.chat(system, tools, call_grammar=cmol.call_grammar(tools))
```

### For a whole reply

At level 3, or for a chat reply without thinking, set the grammar after `cmol_begin` or `cmol_chat_begin`:

```c fragment
static char mem[4096];
const cmol_grammar_t *g = cmol_grammar_compile(rules, NULL, NULL, mem, sizeof mem, NULL, 0);
cmol_chat_begin(&chat, &params);
cmol_session_constrain(session, g, NULL);     /* again for each reply */
```

In Python: `chat.reply(grammar=cmol.Grammar(rules))`. `cmol_grammar_match` and `Grammar.match` test a grammar on a text, without a model.

### What a grammar can't do

- **Make the answer right.** It decides the form. With `"kitchen" | "office"` as the only rooms, "turn on the light in the bath" becomes one of the two. Offer a way out, such as `"unknown"`, and check in your program.
- **Make a model choose well.** On our 90 test requests, with thinking off:

  | Model | Right without | Right with | Acted unasked without | with |
  |-------|---------------|------------|-----------------------|------|
  | Granite 350M | 38 | 47 | 10 | 13 |
  | Qwen3-0.6B | 62 | 62 | 5 | 5 |
  | Qwen3-1.7B | 75 | 75 | 1 | 1 |

  Calls that were broken before are now valid, including those that shouldn't have been made.
- **Finish in time.** A reply cut short by `max_new_tokens` is incomplete. Limit repetitions (`{1,40}` rather than `*`) so that a model can't go on for ever.
- **Say what is allowed.** The model doesn't see the grammar. Describe the form in the prompt too, or it is steered somewhere it didn't want to go.

Choosing a token normally takes no longer than without a grammar. Very ambiguous grammars (more than 64 ways to go on) and very deep nesting (32 levels of rules) are cut off: then some fitting texts can't be written, but never a wrong one.

## Thinking

Qwen3 writes down its thoughts before it answers. They arrive as `CMOL_PIECE_THINK`.

| To | Do |
|----|----|
| hide thoughts | ignore `CMOL_PIECE_THINK` |
| turn thinking off | `cmol_chat_think_limit(&chat, 0)` |
| cap it | `cmol_chat_think_limit(&chat, 60)` |
| watch it, and react | read the pieces as they come; stop calling `cmol_chat_step` whenever you like |
| steer it | write the first thought yourself: [level 2](#level-2-only-the-parts-you-want) |

At the cap, libcmol closes the thought where it is, possibly mid-sentence, and the model answers from what it has. Set the limit before `cmol_chat_begin`.

Thinking is slow, since every thought is a token, and thoughts count towards `max_new_tokens`. They also stay in the context until you rewind or reset. For plain chat, start with thinking off; with tools, start with a cap of about 60.

## Rewinding: one character, many visitors

Reading a long description takes time. Read it once, remember the position, and go back to it for each visitor:

```c fragment
params.max_new_tokens = 0;                    /* only read */
cmol_chat_system(&chat, persona, tools);
cmol_chat_begin(&chat, &params);
while ((r = cmol_chat_step(&chat, &piece)) > 0) {}
int start = cmol_session_pos(s);

for (i = 0; i < n_visitors; i++) {
    params.max_new_tokens = 100;
    cmol_chat_user(&chat, visitor[i]);
    cmol_chat_begin(&chat, &params);
    while ((r = cmol_chat_step(&chat, &piece)) > 0)
        if (piece.kind == CMOL_PIECE_TEXT) fputs(piece.text, stdout);
    cmol_chat_rewind(&chat, start);           /* instant */
}
```

This is also the way out of a full context: rewind, then queue a short summary of what happened.

Characters who talk at the same time need a session each (`cfg.max_sessions`). Sessions share the weights but have their own memory; `cmol_arena_estimate` tells you how much a configuration needs.

## Saving: skip the reading after a restart

Rewinding works while the program runs. To keep what was read after it ends, save it to a file:

```c fragment
int start;
if (cmol_chat_load_file(&chat, "miller.cmol") != CMOL_OK) {
    params.max_new_tokens = 0;                /* only read */
    cmol_chat_system(&chat, persona, tools);
    cmol_chat_begin(&chat, &params);
    while ((r = cmol_chat_step(&chat, &piece)) > 0) {}
    cmol_chat_save_file(&chat, "miller.cmol");
}
start = cmol_session_pos(s);                  /* for cmol_chat_rewind, as before */
```

Reading a system prompt with 6 explained tools (about 750 tokens) and loading it from a file, on one core of an Apple M1:

| Model | Read | Load | File |
|-------|------|------|------|
| Granite 4.0 350M | 5.3 s | 0.03 s | 45 MB |
| Qwen3-0.6B | 9.4 s | 0.13 s | 172 MB |
| Qwen3-1.7B | 23 s | 0.14 s | 172 MB |

Which function when:

| You want to | Use | Cost |
|-------------|-----|------|
| go back to an earlier point | `cmol_chat_rewind` | instant |
| forget everything | `cmol_session_reset`, then `cmol_chat_init` | instant |
| continue after a restart, or keep many conversations with few sessions | `cmol_chat_save_file`, `cmol_chat_load_file` | copying the file |
| continue with another model | save the messages yourself and read them again | reading |

**The file doesn't know your prompt.** If you change the persona or the tools, an old file still loads, and the model goes on using the old text. Put something that changes with the text in the file name, such as a hash of `persona` and `tools`.

What to expect:

- A loaded conversation continues exactly like the saved one, even in the middle of a reply. A tool call that was only half received is lost.
- Queued messages aren't saved: `cmol_chat_save` returns `CMOL_ERR_ARGS` until they have been read. The format, the thinking limit and `params` aren't saved either; set them up as you did before.
- The file only fits the model it was saved with. Another model or quantisation gives `CMOL_ERR_MISMATCH`, a damaged file `CMOL_ERR_INVALID`, a missing or incomplete one `CMOL_ERR_IO`. In each case the chat is empty, so you can read the prompt as if there had been no file.
- `max_ctx` may differ, as long as the tokens fit.
- Files grow with the conversation, not with `max_ctx`: per token 46 KB for SmolLM2-135M, 57 KB for Granite 350M, 229 KB for both Qwen3 models.
- If the power may fail while saving, save under another name and `rename()` it afterwards.
- Load only files you trust. The checksum finds damage, not tampering.

Without a file system, pass a function that takes the data in pieces, for flash memory or a network:

```c fragment
static int to_flash(void *ud, const void *data, size_t n) {
    return flash_append(ud, data, n) ? 0 : 1;     /* 0 = all n bytes written */
}
cmol_chat_save(&chat, to_flash, &partition);
```

At level 3, `cmol_session_save` and `cmol_session_load` do the same for a bare session. Their files and those of a chat can't be mixed up.

## Level 2: only the parts you want

**Write prompts with libcmol, label the output with libcmol, run the loop yourself.** This program puts the first thought in the character's head:

```c
#include <stdio.h>
#include <string.h>
#include "cmol.h"
#include "cmol_chat.h"

int main(int argc, char **argv) {
    static const char thought[] = "<think>\nThis customer owes me money. I should";
    static char buf[4096];
    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cmol_gen_params_t params = CMOL_DEFAULT_PARAMS;
    cmol_prompt_t prompt;
    cmol_split_t split;
    const char *text;
    int32_t token;
    int r, kind;
    if (argc < 2) return 1;

    cfg.max_sessions = 1;
    cmol_model_t *m = cmol_load(argv[1], &cfg, NULL);
    if (!m) return 1;
    cmol_session_t *s = cmol_session_acquire(m);

    cmol_prompt_init(&prompt, &cmol_format_qwen3, buf, sizeof buf);
    cmol_prompt_system(&prompt, "You are Bram, a miller.", NULL);
    cmol_prompt_user(&prompt, "Good morning, Bram!");
    if (cmol_prompt_reply(&prompt, 1) != CMOL_OK) return 1;
    if (prompt.len + sizeof thought > prompt.cap) return 1;
    memcpy(prompt.buf + prompt.len, thought, sizeof thought);
    prompt.len += strlen(thought);

    if (cmol_begin(s, prompt.buf, &params) != CMOL_OK) return 1;
    cmol_prompt_clear(&prompt);              /* ready for the next message */

    cmol_split_init(&split, &cmol_format_qwen3);
    split.kind = CMOL_PIECE_THINK;           /* the reply starts mid-thought */
    while ((r = cmol_step(s, &token)) > 0) {
        if (r != CMOL_STEP_TOKEN) continue;
        cmol_split_feed(&split, cmol_decode_token(m, token));
        while ((kind = cmol_split_next(&split, &text)) != 0) {
            if (kind == CMOL_PIECE_THINK) fprintf(stderr, "%s", text);
            if (kind == CMOL_PIECE_TEXT)  fputs(text, stdout);
        }
    }
    if (cmol_split_end(&split, &text) == CMOL_PIECE_TEXT) fputs(text, stdout);
    printf("\n");

    cmol_session_release(s);
    cmol_free(m);
    return r < 0;
}
```

Either half works alone. Use only `cmol_prompt_*` to parse the raw stream yourself, or only `cmol_split_*` with prompts from your own template.

- Tool calls come from the splitter in fragments: collect `CMOL_PIECE_CALL` until `CMOL_PIECE_CALL_END`.
- Don't call `cmol_prompt_init` again between turns. The prompt remembers that the reply is still open and closes it.
- `cmol_prompt_assistant` adds an earlier reply, for restoring a saved conversation.

**Look for markers across tokens if you parse the stream yourself.** `<tool_call>` is a single token in Qwen3, but the model sometimes spells it out as `<`, `tool`, `_call`, `>`.

You can change level between replies. After a reply at level 3, level 1 carries on, provided the reply was left open as `cmol_step` leaves it.

## Level 3: tokens in, tokens out

```c
#include <stdio.h>
#include "cmol.h"

int main(int argc, char **argv) {
    cmol_config_t cfg = CMOL_DEFAULT_CONFIG;
    cmol_gen_params_t params = CMOL_DEFAULT_PARAMS;
    int32_t token;
    int r;
    if (argc < 2) return 1;

    cfg.max_sessions = 1;
    cmol_model_t *m = cmol_load(argv[1], &cfg, NULL);
    if (!m) return 1;
    cmol_session_t *s = cmol_session_acquire(m);

    if (cmol_begin(s, "<|im_start|>user\nName a colour.<|im_end|>\n"
                      "<|im_start|>assistant\n", &params) != CMOL_OK) return 1;
    while ((r = cmol_step(s, &token)) > 0)
        if (r == CMOL_STEP_TOKEN)
            printf("%d\t%s\n", (int)token, cmol_decode_token(m, token));

    cmol_session_release(s);
    cmol_free(m);
    return r < 0;
}
```

- Special markers in the prompt become special tokens, wherever the text came from. Nothing is defused at this level: clean up untrusted text yourself.
- The token that ends a reply isn't added to the conversation, so start the next prompt with `<|im_end|>\n`.
- `cmol_begin` can interrupt a reply at any point. The text you pass is added after what the model has said so far, which is how the thinking cap works. An empty prompt lets it continue.
- `cmol_generate` is the same loop with a callback.

## Changing the prompt wording

The system prompt and the tool descriptions are arguments: change them freely. The text the library puts around them, such as "You may call one or more functions...", and the markers are in a `cmol_chat_format_t`. To change some of it, copy the model's format and pass the copy:

```c fragment
cmol_chat_format_t fmt = *cmol_chat_detect(model);   /* NULL if unknown: check */
fmt.tools_open = "# Tools\n\nThese control the user's house.\n<tools>\n";
cmol_chat_init(&chat, model, session, &fmt, buf, sizeof buf);
```

From Python:

```python fragment
print(model.format_text("tools_open"))   # the model's own wording
chat = model.chat("You run my house.", tools=tools,
                  format={"tools_open": "# Tools\n\nThese control the user's house.\n<tools>\n"})
```

Other languages needn't know the struct: copy `cmol_chat_format_sizeof()` bytes from `cmol_chat_detect`, then use `cmol_chat_format_set(copy, "tools_open", text)`. The copy and its texts must stay in memory, at the same address, as long as the conversation.

- The built-in wording is what the model was trained with, so other wording can make it call tools less well. Measure it: put the changes in a JSON file and run `eval/run.py` with and without `--format changes.json`.
- `call_open` and `call_close` are what the library looks for in replies. If you change them, `tools_close` must tell the model to write the new ones.
- Role names (`system`, `user`, `assistant`) and the order of the parts are fixed. For anything else, write the prompt yourself (level 3).

## Python and other languages

`make shared` builds a library that any language with a C interface can load. There are no callbacks to deal with. For Python there is a small ready-made module, [`bindings/python/cmol.py`](../bindings/python/cmol.py). This is what it does inside, with nothing to install:

```python
import ctypes as C, sys

lib = C.CDLL("build/libcmol.dylib" if sys.platform == "darwin" else "build/libcmol.so")

class Config(C.Structure):
    _fields_ = [("max_ctx", C.c_int), ("max_sessions", C.c_int), ("prefill_chunk", C.c_int),
                ("log_fn", C.c_void_p), ("log_ud", C.c_void_p),
                ("parallel", C.c_void_p), ("parallel_ud", C.c_void_p),
                ("prompt_cores", C.c_int), ("reply_cores", C.c_int)]

class Params(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_p", C.c_float), ("top_k", C.c_int),
                ("max_new_tokens", C.c_int), ("seed", C.c_uint),
                ("repeat_penalty", C.c_float), ("repeat_last_n", C.c_int)]

class Piece(C.Structure):
    _fields_ = [("kind", C.c_int), ("token", C.c_int32), ("text", C.c_char_p)]

TEXT, THINK, CALL = 1, 2, 3

lib.cmol_load.restype = lib.cmol_session_acquire.restype = C.c_void_p
lib.cmol_strerror.restype = C.c_char_p
lib.cmol_chat_sizeof.restype = C.c_size_t
lib.cmol_load.argtypes = [C.c_char_p, C.POINTER(Config), C.POINTER(C.c_int)]
lib.cmol_session_acquire.argtypes = lib.cmol_session_release.argtypes = [C.c_void_p]
lib.cmol_free.argtypes = [C.c_void_p]
lib.cmol_chat_init.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_char_p, C.c_size_t]
lib.cmol_chat_system.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
lib.cmol_chat_user.argtypes = [C.c_void_p, C.c_char_p]
lib.cmol_chat_think_limit.argtypes = [C.c_void_p, C.c_int]
lib.cmol_chat_begin.argtypes = [C.c_void_p, C.POINTER(Params)]
lib.cmol_chat_step.argtypes = [C.c_void_p, C.POINTER(Piece)]

def check(r):
    if r < 0:
        raise RuntimeError(lib.cmol_strerror(r).decode())
    return r

err = C.c_int()
model = lib.cmol_load(sys.argv[1].encode(), Config(2048, 1, 4, None, None), err)
check(err.value)
session = lib.cmol_session_acquire(model)

chat = C.create_string_buffer(lib.cmol_chat_sizeof())   # keep both alive
buf = C.create_string_buffer(8192)
check(lib.cmol_chat_init(chat, model, session, None, buf, len(buf)))
lib.cmol_chat_think_limit(chat, 0)

def ask(text):
    check(lib.cmol_chat_user(chat, text.encode()))
    check(lib.cmol_chat_begin(chat, Params(0.8, 0.95, 40, 100, 0, 1.0, 64)))
    piece = Piece()
    while check(lib.cmol_chat_step(chat, piece)):
        if piece.kind:
            yield piece.kind, piece.text

check(lib.cmol_chat_system(chat, b"You are a friendly innkeeper.", None))
reply = b"".join(text for kind, text in ask("Do you have a room?") if kind == TEXT)
print(reply.decode(errors="replace"))

lib.cmol_session_release(session)
lib.cmol_free(model)
```

With `cmol.py`, saving looks like this:

```python fragment
chat = model.chat(think_limit=0)
try:
    start = chat.load("house.cmol")
except cmol.CmolError:
    chat.close()
    chat = model.chat(system, tools, think_limit=0)
    start = chat.mark()
    chat.save("house.cmol")
```

For raw streams, bind `cmol_begin`, `cmol_step` and `cmol_decode_token` the same way and do the rest in your language.

In a runtime with its own scheduler, such as an Erlang-style VM, make one `cmol_step` or `cmol_chat_step` the unit of work. A step can still take many milliseconds, so run it where blocking is allowed. The longest steps read four prompt tokens at once; see [Reading the prompt](#reading-the-prompt). One thread at a time may use a session; different sessions can run in parallel.

## Embedding

From another makefile, include `cmol.mk`, compile `$(CMOL_SRCS)` with `$(CMOL_CFLAGS)` and link with `$(CMOL_LIBS)`.

| Setting | Single header | Leaves out |
|---------|---------------|------------|
| `CMOL_CHAT=0` | `CMOL_NO_CHAT` | `cmol_chat.h` |
| `CMOL_FILES=0` | `CMOL_NO_FILES` | loading and saving by path |
| `CMOL_THREADS=0` | `CMOL_NO_THREADS` | the session lock and `cmol_threads.h` |
| `CMOL_CLOCK=0` | `CMOL_NO_CLOCK` | random seeds; set `params.seed` yourself |
| `CMOL_PLATFORM=none` | the last three | everything that needs an operating system |

### Reading the prompt

On ARM CPUs with NEON, and on the Pi Zero, a step reads four prompt tokens at once. Every weight is then unpacked once for four tokens, which makes reading 1.6 to 2 times as fast on an Apple M1. The result is the same, and replies are no slower or faster. Up to three tokens at the end are read one by one.

Such a step takes two to three times as long as one that reads a single token. If your program has something else to do in between, such as drawing a frame, set `prefill_chunk = 1` in `cmol_config_t`: more, shorter steps, and slower in total. It also saves some memory per session (70 to 260 KB with our test models) and stack:

| Largest buffer on the stack | `prefill_chunk = 4` | `prefill_chunk = 1` |
|-----------------------------|---------------------|---------------------|
| 64-bit ARM | 21 KB | 11 KB |
| 64-bit ARM, `-DCMOL_NEON_CHUNK=2048` (slower with wide models) | 11 KB | 3 KB |
| 32-bit ARM with NEON | 11 KB | 3 KB |
| Pi Zero | 10 KB | 5 KB |

With a grammar, about 13 KB on every CPU, if that is more.

### Several cores

libcmol uses one core unless you give it a way to use more. On Linux and macOS, `cmol_threads.h` has one:

```c
#include "cmol_threads.h"

cmol_threads_t *pool = cmol_threads_create(4);
cmol_config_t   cfg  = CMOL_DEFAULT_CONFIG;
cfg.parallel     = cmol_threads_run;
cfg.parallel_ud  = pool;
cfg.prompt_cores = 4;
cfg.reply_cores  = 2;    /* 0 = same as prompt_cores */
/* cmol_load(), use, cmol_free(), then: */
cmol_threads_free(pool);
```

In Python: `Model(path, cores=4, reply_cores=2)`.

The results are bit for bit the same with any number of cores. Tokens per second on an Apple M1 (4 fast and 4 slow cores), reading 400 tokens and then replying:

| Cores | Qwen3-0.6B reading | replying | Qwen3-1.7B reading | replying |
|-------|--------------------|----------|--------------------|----------|
| 1 | 107 | 42 | 38 | 18 |
| 2 | 176 | 72 | 61 | 29 |
| 4 | 252 | 88 | 87 | 39 |
| 6 | 191 | 65 | 80 | 32 |

- **More isn't always faster.** Don't use more than the number of fast cores that are free. Replies read nearly the whole model from memory for every token, so on a small board they may be fastest with fewer cores than reading.
- **Measure it:** `build/examples/bench model.gguf -c 4 -C 2` uses 4 cores for reading and 2 for replies.
- The threads wait busily during a token and sleep between replies, so expect the cores to be fully used while the model works.
- Each extra core takes some memory per session, for example 64 KB for Qwen3-0.6B with a `max_ctx` of 2048, plus the stack of its thread.
- One pool can serve several models and sessions. If two sessions generate at the same moment, one gets the extra threads and the other works on its own core.

If your program already has a thread pool or its own scheduler, write the function yourself. It calls `task(arg, i, n)` once for each `i` from 0 to `n-1` and returns when all are done. It is called hundreds of times per token, so handing over work has to take microseconds, not milliseconds.

### Long contexts and the CPU's cache

For every token, the model goes back over all earlier ones, 32 at a time by default. If your CPU has an unusual cache, another block size may be faster: compile with `-DCMOL_ATTN_BLOCK=64`, or any multiple of 4, and compare with `build/examples/bench model.gguf -p 1001 -r 1`. The results stay the same.

`cmol_load_buffer` loads a model from memory. See [examples/baremetal](../examples/baremetal).

## When something goes wrong

| What you see | Why, and what to do |
|--------------|---------------------|
| `CMOL_ERR_UNSUPPORTED` from `cmol_load` | a model family or quantisation libcmol can't run correctly |
| `CMOL_ERR_UNSUPPORTED` from a chat function | unknown chat format, or tools with a model that has none |
| `CMOL_ERR_TRUNC` | `buf` is too small. When queuing, nothing was added and you can carry on |
| `CMOL_ERR_CTX_FULL` | the messages don't fit. They stay queued: `cmol_chat_rewind` drops them, a larger `max_ctx` avoids it |
| no text at all | the thoughts used up `max_new_tokens`: raise it, or limit thinking |
| the reply stops early | `max_new_tokens`, or the context is full: `piece.token` is -1 with `CMOL_STEP_DONE`. A call cut short this way isn't returned |
| a grammar returns NULL | pass `msg`: it names the line or rule |
| the model ignores its tools | a thinking limit of about 60 rather than 0, `repeat_penalty = 1.0f`, better descriptions, a system message that says when to use them, fewer tools |
| replies differ between builds or machines | expected, even with temperature 0. Rounding differs with the compiler and CPU, and can tip the choice between two likely tokens. The same build on the same machine repeats itself, given the same `seed` |
