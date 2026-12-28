/*
 * cmol.c — unity build root for libcmol
 *
 * This is the only file the build system needs to compile.
 * All source files are included here in dependency order.
 *
 * To build the library:
 *   cc -std=c99 -O2 -I include -I src -c src/cmol.c -o build/cmol.o
 *   ar rcs build/libcmol.a build/cmol.o
 *
 * Or simply: make release
 */

/* Sub-files are included in topological dependency order.
 * Each .c file includes only its own .h; include guards prevent
 * double-inclusion of the shared headers (cmol_internal.h, platform.h). */

#include "platform.c"
#include "arena.c"
#include "gguf.c"
#include "tokenizer.c"
#include "quant.c"
#include "model.c"   /* defines cmol__find_blk, cmol_rms_norm, cmol_rope_apply */
#include "attn.c"    /* uses the above helpers; defines cmol_attn_forward       */
#include "sampler.c"
#include "grammar.c"
#include "api.c"
#include "save.c"
#ifndef CMOL_NO_THREADS
#  include "threads.c"  /* public API only */
#endif
#ifndef CMOL_NO_CHAT
#  include "chat.c"  /* public API only */
#endif
