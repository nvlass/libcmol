/*
 * grammar.h — GBNF grammars: compiling and matching
 *
 * Internal header — not part of the public API.
 */

#ifndef CMOL_GRAMMAR_H
#define CMOL_GRAMMAR_H

#include "../include/cmol.h"

/*
 * Everything the grammar allows next, as a set of stacks.  A stack is what is
 * still to be read: its top is always a byte or a byte set, below it are the
 * places to return to.  Alternatives that don't fit are dropped, so a very
 * deeply nested text can't be nested further.
 */
#ifndef CMOL_GRAMMAR_STACKS
#  define CMOL_GRAMMAR_STACKS 64
#endif
#ifndef CMOL_GRAMMAR_DEPTH
#  define CMOL_GRAMMAR_DEPTH 32  /* at most 255 */
#endif

typedef struct {
    int      n;
    int      done;    /* the text read so far is complete */
    uint8_t  depth[CMOL_GRAMMAR_STACKS];
    uint16_t at[CMOL_GRAMMAR_STACKS][CMOL_GRAMMAR_DEPTH];
} cmol_grammar_state_t;

void cmol_grammar_start(const cmol_grammar_t *g, cmol_grammar_state_t *st);

/*
 * Read `text`.  Returns whether the grammar allows it, and if so stores the new
 * state in *to, unless that is NULL.  `to` may be `from`.  literal = 1: only
 * where the grammar has quoted text, not where it has a [class].  That is for
 * special tokens.
 */
int cmol_grammar_read(const cmol_grammar_t *g, const cmol_grammar_state_t *from,
                      cmol_grammar_state_t *to, const char *text, int literal);

/* Which bytes can come next: bit b of bits[b / 8]. */
void cmol_grammar_first(const cmol_grammar_t *g, const cmol_grammar_state_t *st,
                        uint8_t bits[32]);

#endif /* CMOL_GRAMMAR_H */
