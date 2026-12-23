/*
 * tokenizer.c — BPE tokenizer
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * Supports byte-level BPE (tokenizer.ggml.model = "gpt2": SmolLM2/3, Qwen3)
 * and SentencePiece-style BPE ("llama").
 *
 * Algorithm summary:
 *   1. Pre-tokenize: inject ▁ dummy prefix; replace ' ' with ▁; look up
 *      each UTF-8 character in the vocab (byte fallback on miss).
 *   2. BPE merge loop: O(w²) greedy scan; practical for w ≤ BPE_WORK_MAX.
 *   3. cmol_tokenizer_build() constructs three index arrays so that both
 *      string→ID and pair→rank lookups run in O(log n).
 */

#include "tokenizer.h"
#include "arena.h"     /* cmol_arena_alloc, cmol_arena_alloc_n */

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

/* =========================================================================
 * qsort comparator state — valid only during cmol_tokenizer_build().
 *
 * Not thread-safe for concurrent cmol_load() calls.  In practice, model
 * loading is single-threaded; document this limitation.
 * ====================================================================== */

static const char   **g_bld_vocab;   /* vocab pointer for vocab sort      */
static const int32_t *g_bld_ml;      /* merge_left  for merge sort        */
static const int32_t *g_bld_mr;      /* merge_right for merge sort        */

/* Sort vocab indices by the string they point to. */
static int cmp_vocab_idx(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    return strcmp(g_bld_vocab[ia], g_bld_vocab[ib]);
}

/* Sort merge indices by packed (left<<32 | right). */
static int cmp_merge_idx(const void *a, const void *b) {
    int32_t ia = *(const int32_t *)a;
    int32_t ib = *(const int32_t *)b;
    uint64_t ka = ((uint64_t)(uint32_t)g_bld_ml[ia] << 32) | (uint32_t)g_bld_mr[ia];
    uint64_t kb = ((uint64_t)(uint32_t)g_bld_ml[ib] << 32) | (uint32_t)g_bld_mr[ib];
    if (ka < kb) return -1;
    if (ka > kb) return  1;
    return 0;
}

/* =========================================================================
 * Binary search helpers
 * ====================================================================== */

/*
 * find_token_id — return the vocab index whose string equals `s`, or -1.
 * Requires tok->vocab_sort_idx to be populated by cmol_tokenizer_build().
 */
static int32_t find_token_id(const cmol_tokenizer_t *tok, const char *s) {
    if (!tok->vocab_sort_idx || tok->vocab_size == 0) return -1;
    int lo = 0, hi = tok->vocab_size - 1;
    while (lo <= hi) {
        int     mid = (lo + hi) >> 1;
        int32_t idx = tok->vocab_sort_idx[mid];
        int     cmp = strcmp(tok->vocab[idx], s);
        if (cmp == 0) return idx;
        if (cmp  < 0) lo = mid + 1;
        else          hi = mid - 1;
    }
    return -1;
}

/*
 * find_merge_rank — return the rank (original merge index = priority) of
 * the merge rule (L, R), or -1 if the pair has no merge rule.
 * Rank 0 = highest priority (applied first).
 */
static int32_t find_merge_rank(const cmol_tokenizer_t *tok,
                                int32_t L, int32_t R) {
    if (!tok->msort_idx || tok->n_merges == 0 || L < 0 || R < 0) return -1;
    uint64_t target = ((uint64_t)(uint32_t)L << 32) | (uint32_t)R;
    int lo = 0, hi = tok->n_merges - 1;
    while (lo <= hi) {
        int     mid = (lo + hi) >> 1;
        int32_t idx = tok->msort_idx[mid];
        uint64_t key = ((uint64_t)(uint32_t)tok->merge_left[idx]  << 32)
                     |              (uint32_t)tok->merge_right[idx];
        if (key == target) return idx;   /* idx IS the priority rank */
        if (key  < target) lo = mid + 1;
        else               hi = mid - 1;
    }
    return -1;
}

/* =========================================================================
 * UTF-8 helpers
 * ====================================================================== */

/* Returns the byte length of the UTF-8 sequence that starts with byte `c`. */
static int utf8_seqlen(unsigned char c) {
    if ((c & 0x80) == 0x00) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1; /* invalid / continuation byte — treat as 1 */
}

/* Parse one UTF-8 codepoint from *p, advancing *p past it. */
static unsigned int utf8_next_cp(const char **p) {
    const unsigned char *u = (const unsigned char *)*p;
    unsigned int cp; int seqlen, i;
    if (!u || !*u) return 0;
    if      (u[0] < 0x80u) { cp = u[0]; seqlen = 1; }
    else if (u[0] < 0xC0u) { (*p)++; return 0xFFFDu; } /* bare continuation */
    else if (u[0] < 0xE0u) { cp = u[0] & 0x1Fu; seqlen = 2; }
    else if (u[0] < 0xF0u) { cp = u[0] & 0x0Fu; seqlen = 3; }
    else                   { cp = u[0] & 0x07u; seqlen = 4; }
    for (i = 1; i < seqlen; i++) {
        if ((u[i] & 0xC0u) != 0x80u) break; /* truncated */
        cp = (cp << 6) | (u[i] & 0x3Fu);
    }
    *p += seqlen;
    return cp;
}

/* Encode Unicode codepoint cp as UTF-8 into buf[]; return byte length (1-4). */
static int cp_to_utf8(unsigned int cp, char buf[4]) {
    if (cp < 0x80u) {
        buf[0] = (char)cp; return 1;
    } else if (cp < 0x800u) {
        buf[0] = (char)(0xC0u | (cp >> 6));
        buf[1] = (char)(0x80u | (cp & 0x3Fu)); return 2;
    } else if (cp < 0x10000u) {
        buf[0] = (char)(0xE0u | (cp >> 12));
        buf[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = (char)(0x80u | (cp & 0x3Fu)); return 3;
    } else {
        buf[0] = (char)(0xF0u | (cp >> 18));
        buf[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        buf[2] = (char)(0x80u | ((cp >> 6)  & 0x3Fu));
        buf[3] = (char)(0x80u | (cp & 0x3Fu)); return 4;
    }
}

/* =========================================================================
 * GPT-2 byte-to-unicode mapping
 *
 * GPT-2 represents each byte 0x00-0xFF as a single Unicode codepoint so
 * that every byte sequence has a lossless text representation:
 *
 *   "Kept" bytes (map to themselves):
 *     0x21-0x7E  (printable ASCII: '!' to '~')
 *     0xA1-0xAC  (¡ to ¬)
 *     0xAE-0xFF  (® to ÿ)
 *
 *   "Extra" bytes (68 values, mapped to U+0100..U+0143 in byte-value order):
 *     0x00-0x20  → U+0100-U+0120  (U+0120 = Ġ = space 0x20)
 *     0x7F       → U+0121
 *     0x80-0xA0  → U+0122-U+0142
 *     0xAD       → U+0143
 * ====================================================================== */

/* Input byte → GPT-2 Unicode codepoint. */
static unsigned int gpt2_byte_to_cp(unsigned char b) {
    if (b <= 0x20u)              return 0x0100u + b;          /* 0x00-0x20 */
    if (b <= 0x7Eu)              return b;                    /* 0x21-0x7E */
    if (b == 0x7Fu)              return 0x0121u;
    if (b <= 0xA0u)              return 0x0122u + (b - 0x80u); /* 0x80-0xA0 */
    if (b == 0xADu)              return 0x0143u;
    return b;                                                  /* kept */
}

/* GPT-2 Unicode codepoint → original byte (inverse of gpt2_byte_to_cp). */
static unsigned char gpt2_cp_to_byte(unsigned int cp) {
    if (cp >= 0x0100u && cp <= 0x0120u) return (unsigned char)(cp - 0x0100u);
    if (cp == 0x0121u)                  return 0x7Fu;
    if (cp >= 0x0122u && cp <= 0x0142u) return (unsigned char)(0x80u + (cp - 0x0122u));
    if (cp == 0x0143u)                  return 0xADu;
    return (unsigned char)(cp & 0xFFu); /* kept bytes pass through */
}

/* =========================================================================
 * cmol_tokenizer_build
 * ====================================================================== */

/* Tokens written verbatim in prompts, never produced by merging. */
static int is_special(const cmol_tokenizer_t *tok, int id) {
    return tok->token_type &&
           (tok->token_type[id] == CMOL_TOKEN_CONTROL ||
            tok->token_type[id] == CMOL_TOKEN_USER_DEFINED) &&
           tok->vocab[id][0] != '\0';
}

int cmol_tokenizer_is_stop(const cmol_tokenizer_t *tok, int32_t id) {
    for (int i = 0; i < tok->n_stop; i++)
        if (tok->stop_ids[i] == id) return 1;
    return 0;
}

static void add_stop(cmol_tokenizer_t *tok, int32_t id) {
    if (id >= 0 && tok->n_stop < CMOL_MAX_STOP && !cmol_tokenizer_is_stop(tok, id))
        tok->stop_ids[tok->n_stop++] = id;
}

/* GGUF names one EOS, but chat models may also end with another token
 * (Llama 3.2: <|eot_id|>, <|eom_id|>, <|end_of_text|>).  Like llama.cpp, find
 * them by text; unlike it, only among special tokens, so that an ordinary
 * "</s>" in generated HTML doesn't end the reply. */
static void find_stop_tokens(cmol_tokenizer_t *tok) {
    static const char *const names[] = {
        "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>",
        "<|end_of_text|>", "<|end|>", "<end_of_turn>", "<eos>", "</s>",
    };
    add_stop(tok, tok->eos_id);
    if (!tok->token_type) return;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        int32_t id = find_token_id(tok, names[i]);
        if (id >= 0 && is_special(tok, id)) add_stop(tok, id);
    }
}

cmol_err_t cmol_tokenizer_build(cmol_tokenizer_t *tok, cmol_arena_t *arena) {
    if (!tok || !arena)           return CMOL_ERR_ARGS;
    if (tok->vocab_size == 0)     return CMOL_ERR_INVALID;

    int V = tok->vocab_size;
    int M = tok->n_merges;

    /* ------------------------------------------------------------------
     * 1. vocab_sort_idx[V] — sorted by vocab string for string→ID lookup.
     * ------------------------------------------------------------------ */
    tok->vocab_sort_idx =
        (int32_t *)cmol_arena_alloc_n(arena, (size_t)V, sizeof(int32_t));
    if (!tok->vocab_sort_idx) return CMOL_ERR_OOM;

    for (int i = 0; i < V; i++) tok->vocab_sort_idx[i] = (int32_t)i;
    g_bld_vocab = tok->vocab;
    qsort(tok->vocab_sort_idx, (size_t)V, sizeof(int32_t), cmp_vocab_idx);

    /* ------------------------------------------------------------------
     * 2. msort_idx[M] — sorted by pack64(left, right) for pair→rank.
     * ------------------------------------------------------------------ */
    if (M > 0) {
        tok->msort_idx =
            (int32_t *)cmol_arena_alloc_n(arena, (size_t)M, sizeof(int32_t));
        if (!tok->msort_idx) return CMOL_ERR_OOM;

        for (int i = 0; i < M; i++) tok->msort_idx[i] = (int32_t)i;
        g_bld_ml = tok->merge_left;
        g_bld_mr = tok->merge_right;
        qsort(tok->msort_idx, (size_t)M, sizeof(int32_t), cmp_merge_idx);
    }

    /* ------------------------------------------------------------------
     * 3. merge_result[M] — result token ID for each merge rule.
     *    Concatenate vocab[left] + vocab[right], look up in sorted vocab.
     * ------------------------------------------------------------------ */
    if (M > 0) {
        tok->merge_result =
            (int32_t *)cmol_arena_alloc_n(arena, (size_t)M, sizeof(int32_t));
        if (!tok->merge_result) return CMOL_ERR_OOM;

        char concat[256];
        for (int i = 0; i < M; i++) {
            int32_t L = tok->merge_left[i];
            int32_t R = tok->merge_right[i];
            if (L < 0 || L >= V || R < 0 || R >= V) {
                tok->merge_result[i] = tok->unk_id;
                continue;
            }
            const char *ls = tok->vocab[L];
            const char *rs = tok->vocab[R];
            size_t ll = strlen(ls), rl = strlen(rs);
            if (ll + rl >= sizeof concat) {
                tok->merge_result[i] = tok->unk_id;
                continue;
            }
            memcpy(concat, ls, ll);
            memcpy(concat + ll, rs, rl);
            concat[ll + rl] = '\0';
            int32_t rid = find_token_id(tok, concat);
            tok->merge_result[i] = (rid >= 0) ? rid : tok->unk_id;
        }
    }

    if (tok->token_type) {
        int ns = 0;
        for (int i = 0; i < V; i++) ns += is_special(tok, i);
        tok->special_ids =
            (int32_t *)cmol_arena_alloc_n(arena, (size_t)ns, sizeof(int32_t));
        if (!tok->special_ids) return CMOL_ERR_OOM;
        for (int i = 0; i < V; i++)
            if (is_special(tok, i)) tok->special_ids[tok->n_special++] = i;
    }
    find_stop_tokens(tok);

    /* ------------------------------------------------------------------
     * 4. decoded_vocab[V] — output form of each token:
     *      <0xNN> byte tokens    → single-byte string  "\xNN"
     *      ▁ (U+2581) prefix     → replace ▁ with ' '
     *      everything else       → point directly at vocab[i]
     * ------------------------------------------------------------------ */
    tok->decoded_vocab =
        (const char **)cmol_arena_alloc_n(arena, (size_t)V, sizeof(char *));
    if (!tok->decoded_vocab) return CMOL_ERR_OOM;

    for (int i = 0; i < V; i++) {
        const char *s = tok->vocab[i];

        /* ------------------------------------------------------------------
         * GPT-2 byte-level BPE: every vocab token is a sequence of GPT-2
         * Unicode codepoints; decode each codepoint back to the original byte.
         * Control tokens (special markers) are kept as-is.
         * ------------------------------------------------------------------ */
        if (tok->tok_model == CMOL_TOK_GPT2) {
            int is_ctrl = is_special(tok, i);
            if (!is_ctrl) {
                /* Walk the UTF-8 string, decode each codepoint → byte. */
                char dbuf[256];
                int  dlen = 0;
                const char *p = s;
                while (*p && dlen < (int)sizeof(dbuf) - 1) {
                    unsigned int cp = utf8_next_cp(&p);
                    if (!cp) break;
                    dbuf[dlen++] = (char)gpt2_cp_to_byte(cp);
                }
                dbuf[dlen] = '\0';
                if (dlen > 0) {
                    char *ds = (char *)cmol_arena_alloc(arena,
                                                        (size_t)dlen + 1, 1);
                    if (!ds) return CMOL_ERR_OOM;
                    memcpy(ds, dbuf, (size_t)dlen + 1);
                    tok->decoded_vocab[i] = ds;
                    continue;
                }
            }
            /* Control token or empty decode → alias raw string. */
            tok->decoded_vocab[i] = s;
            continue;
        }

        /* ------------------------------------------------------------------
         * SentencePiece / Llama-style BPE
         * ------------------------------------------------------------------ */

        /* Byte token?  Prefer the token_type flag; fall back to heuristic. */
        int is_byte = tok->token_type &&
                      (tok->token_type[i] == CMOL_TOKEN_BYTE);
        if (!is_byte) {
            /* Heuristic: exactly "<0x??>" — 6 chars */
            int n = (int)strlen(s);
            if (n == 6 && s[0]=='<' && s[1]=='0' && s[2]=='x' && s[5]=='>')
                is_byte = 1;
        }
        if (is_byte) {
            unsigned bv = 0;
            if (sscanf(s, "<0x%02x>", &bv) == 1) {
                char *ds = (char *)cmol_arena_alloc(arena, 2, 1);
                if (!ds) return CMOL_ERR_OOM;
                ds[0] = (char)(unsigned char)bv;
                ds[1] = '\0';
                tok->decoded_vocab[i] = ds;
                continue;
            }
        }

        /* ▁ prefix (U+2581 = 0xE2 0x96 0x81)? */
        if ((unsigned char)s[0] == 0xE2 &&
            (unsigned char)s[1] == 0x96 &&
            (unsigned char)s[2] == 0x81) {
            size_t rest = strlen(s + 3);
            char *ds = (char *)cmol_arena_alloc(arena, rest + 2, 1);
            if (!ds) return CMOL_ERR_OOM;
            ds[0] = ' ';
            if (rest) memcpy(ds + 1, s + 3, rest);
            ds[rest + 1] = '\0';
            tok->decoded_vocab[i] = ds;
            continue;
        }

        /* No transformation needed — alias original string. */
        tok->decoded_vocab[i] = s;
    }

    return CMOL_OK;
}

/* =========================================================================
 * cmol_tokenizer_encode
 * ====================================================================== */

/*
 * Maximum number of initial tokens (before merges) that the working buffer
 * can hold.  One token per UTF-8 byte in the worst case (all byte fallback).
 * Covers prompts up to ~4 KB; O(w²) BPE merge is fast enough for w ≤ 4096.
 */
#define BPE_WORK_MAX 4096

/* UTF-8 encoding of ▁ (U+2581 LOWER ONE EIGHTH BLOCK — SP word boundary) */
static const char SPIECE_PREFIX[4] = "\xe2\x96\x81";  /* 3 bytes + NUL */

/* Longest special token matching verbatim at `p`; returns its ID or -1. */
static int32_t match_special(const cmol_tokenizer_t *tok, const char *p,
                             size_t *len) {
    int32_t best = -1;
    *len = 0;
    for (int i = 0; i < tok->n_special; i++) {
        const char *s = tok->vocab[tok->special_ids[i]];
        if (*s != *p) continue;
        size_t sl = strlen(s);
        if (sl > *len && strncmp(p, s, sl) == 0) {
            *len = sl;
            best = tok->special_ids[i];
        }
    }
    return best;
}

/* Greedy BPE: repeatedly apply the highest-priority merge.  Returns the new
 * length.  O(w²), so callers pass one word at a time where they can. */
static int bpe_merge(const cmol_tokenizer_t *tok, int32_t *work, int w) {
    if (tok->n_merges <= 0 || !tok->merge_result || !tok->msort_idx) return w;
    while (w > 1) {
        int     best_pos  = -1;
        int32_t best_rank = INT32_MAX;
        for (int i = 0; i < w - 1; i++) {
            int32_t rank = find_merge_rank(tok, work[i], work[i + 1]);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_pos  = i;
            }
        }
        if (best_pos < 0) break;
        work[best_pos] = tok->merge_result[best_rank];
        for (int i = best_pos + 1; i < w - 1; i++) work[i] = work[i + 1];
        w--;
    }
    return w;
}

/* =========================================================================
 * Word splitting for byte-level BPE
 *
 * Hand-written equivalents of the regexes llama.cpp uses for each
 * tokenizer.ggml.pre value.  ASCII is exact.  Other scripts use a compact
 * approximation of the Unicode classes: anything not listed is a letter.
 * ====================================================================== */

typedef enum { CH_LETTER, CH_NUMBER, CH_SPACE, CH_OTHER } char_class_t;

typedef struct { unsigned int lo, hi; uint8_t cls; } cp_range_t;

static char_class_t cp_class(unsigned int cp) {
    static const cp_range_t ranges[] = { /* sorted; first match wins */
        { 0x0085, 0x0085, CH_SPACE  }, { 0x00A0, 0x00A0, CH_SPACE  },
        { 0x00AA, 0x00AA, CH_LETTER }, { 0x00B2, 0x00B3, CH_NUMBER },
        { 0x00B5, 0x00B5, CH_LETTER }, { 0x00B9, 0x00B9, CH_NUMBER },
        { 0x00BA, 0x00BA, CH_LETTER }, { 0x00BC, 0x00BE, CH_NUMBER },
        { 0x0080, 0x00BF, CH_OTHER  }, { 0x00D7, 0x00D7, CH_OTHER  },
        { 0x00F7, 0x00F7, CH_OTHER  }, { 0x02C2, 0x02C5, CH_OTHER  },
        { 0x02D2, 0x02DF, CH_OTHER  }, { 0x0300, 0x036F, CH_OTHER  },
        { 0x0375, 0x0375, CH_OTHER  }, { 0x037E, 0x037E, CH_OTHER  },
        { 0x0384, 0x0385, CH_OTHER  }, { 0x0387, 0x0387, CH_OTHER  },
        { 0x0589, 0x058F, CH_OTHER  }, { 0x0591, 0x05CF, CH_OTHER  },
        { 0x05F3, 0x061F, CH_OTHER  }, { 0x064B, 0x065F, CH_OTHER  },
        { 0x0660, 0x0669, CH_NUMBER }, { 0x066A, 0x066D, CH_OTHER  },
        { 0x06F0, 0x06F9, CH_NUMBER }, { 0x0966, 0x096F, CH_NUMBER },
        { 0x1680, 0x1680, CH_SPACE  }, { 0x2000, 0x200A, CH_SPACE  },
        { 0x2028, 0x2029, CH_SPACE  }, { 0x202F, 0x202F, CH_SPACE  },
        { 0x205F, 0x205F, CH_SPACE  }, { 0x2070, 0x2070, CH_NUMBER },
        { 0x2071, 0x2071, CH_LETTER }, { 0x2074, 0x2079, CH_NUMBER },
        { 0x207F, 0x207F, CH_LETTER }, { 0x2080, 0x2089, CH_NUMBER },
        { 0x2150, 0x2189, CH_NUMBER }, { 0x2460, 0x249B, CH_NUMBER },
        { 0x2000, 0x2BFF, CH_OTHER  }, { 0x3000, 0x3000, CH_SPACE  },
        { 0x3001, 0x3004, CH_OTHER  }, { 0x3007, 0x3007, CH_NUMBER },
        { 0x3008, 0x3020, CH_OTHER  }, { 0x3030, 0x3030, CH_OTHER  },
        { 0x30FB, 0x30FB, CH_OTHER  }, { 0xE000, 0xF8FF, CH_OTHER  },
        { 0xFE00, 0xFE6F, CH_OTHER  }, { 0xFF10, 0xFF19, CH_NUMBER },
        { 0xFF01, 0xFF20, CH_OTHER  }, { 0xFF3B, 0xFF40, CH_OTHER  },
        { 0xFF5B, 0xFF65, CH_OTHER  }, { 0xFFFC, 0xFFFD, CH_OTHER  },
        { 0x1F000, 0x1FAFF, CH_OTHER }, { 0xE0000, 0x10FFFF, CH_OTHER },
    };
    if (cp < 0x80) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return CH_LETTER;
        if (cp >= '0' && cp <= '9')                               return CH_NUMBER;
        if (cp == ' ' || (cp >= 9 && cp <= 13))                   return CH_SPACE;
        return CH_OTHER;
    }
    for (size_t i = 0; i < sizeof ranges / sizeof ranges[0]; i++)
        if (cp >= ranges[i].lo && cp <= ranges[i].hi)
            return (char_class_t)ranges[i].cls;
    return CH_LETTER;
}

/* Class of the character at *p; advances *p past it (never beyond `end`). */
static char_class_t next_class(const char **p, const char *end) {
    const char *s = *p;
    if (end - s < utf8_seqlen((unsigned char)*s)) { *p = end; return CH_OTHER; }
    unsigned int cp = utf8_next_cp(&s);
    *p = s > *p ? s : *p + 1;
    return cp_class(cp);
}

/* Skip up to `max` characters of class `cls`. */
static const char *skip_class(const char *p, const char *end,
                              char_class_t cls, int max) {
    while (p < end && max-- > 0) {
        const char *q = p;
        if (next_class(&q, end) != cls) break;
        p = q;
    }
    return p;
}

/* Length of 's 't 're 've 'm 'll 'd at p, or 0. */
static size_t contraction_len(const char *p, const char *end, int any_case) {
    static const char *const sfx[] = { "s", "t", "re", "ve", "m", "ll", "d" };
    if (*p != '\'') return 0;
    for (size_t i = 0; i < sizeof sfx / sizeof sfx[0]; i++) {
        size_t l = strlen(sfx[i]), j;
        if ((size_t)(end - p) < l + 1) continue;
        for (j = 0; j < l; j++) {
            char ch = p[1 + j];
            if (any_case && ch >= 'A' && ch <= 'Z') ch = (char)(ch + 32);
            if (ch != sfx[i][j]) break;
        }
        if (j == l) return l + 1;
    }
    return 0;
}

/* Byte length of the first word in the non-empty range [p, end). */
static size_t pretok_len(const char *p, const char *end, int pre) {
    int          gpt2 = pre == CMOL_PRE_GPT2 || pre == CMOL_PRE_SMOLLM;
    const char  *after = p, *q, *r;
    char_class_t first = next_class(&after, end);
    char_class_t second = CH_SPACE;
    size_t       n;

    if ((n = contraction_len(p, end, !gpt2)) > 0) return n;
    if (after < end) { q = after; second = next_class(&q, end); }

    if (first == CH_LETTER) return (size_t)(skip_class(p, end, CH_LETTER, INT_MAX) - p);
    if (first == CH_NUMBER) {
        int max = pre == CMOL_PRE_GPT2 ? INT_MAX : pre == CMOL_PRE_LLAMA3 ? 3 : 1;
        return (size_t)(skip_class(p, end, CH_NUMBER, max) - p);
    }
    /* One leading character joins the word: a space for GPT-2, any
     * non-newline symbol or space otherwise. */
    if (second == CH_LETTER && (gpt2 ? *p == ' ' : *p != '\r' && *p != '\n'))
        return (size_t)(skip_class(after, end, CH_LETTER, INT_MAX) - p);
    if (second == CH_NUMBER && *p == ' ' && pre == CMOL_PRE_GPT2)
        return (size_t)(skip_class(after, end, CH_NUMBER, INT_MAX) - p);

    if (first == CH_OTHER || (*p == ' ' && second == CH_OTHER)) {
        q = skip_class(first == CH_OTHER ? p : after, end, CH_OTHER, INT_MAX);
        if (!gpt2) while (q < end && (*q == '\r' || *q == '\n')) q++;
        return (size_t)(q - p);
    }

    /* Whitespace run. */
    q = skip_class(p, end, CH_SPACE, INT_MAX);
    if (!gpt2) {
        for (r = q; r > p; r--)
            if (r[-1] == '\n' || r[-1] == '\r') return (size_t)(r - p);
    }
    if (q == end) return (size_t)(q - p);
    if (pre == CMOL_PRE_SMOLLM) { /* digits were split off first */
        r = q;
        if (next_class(&r, end) == CH_NUMBER) return (size_t)(q - p);
    }
    /* Leave the last space for the next word. */
    for (r = p; ; r = after) {
        after = r;
        next_class(&after, end);
        if (after >= q) break;
    }
    return r > p ? (size_t)(r - p) : (size_t)(q - p);
}

int cmol_tokenizer_encode(const cmol_tokenizer_t *tok,
                           const char             *text,
                           int32_t                *out,
                           int                     out_cap,
                           int                     add_bos) {
    if (!tok || !text || !out || out_cap <= 0) return CMOL_ERR_ARGS;
    if (!tok->vocab_sort_idx || !tok->decoded_vocab)
        return CMOL_ERR_UNSUPPORTED; /* build() not called */

    int n = 0;          /* tokens written to `out`          */
    int overflowed = 0; /* BPE work buffer overflowed       */

    /* Optional BOS special token */
    if (add_bos && tok->bos_id >= 0) {
        if (n >= out_cap) return CMOL_ERR_TRUNC;
        out[n++] = tok->bos_id;
    }

    /* ----------------------------------------------------------------
     * Pre-tokenisation — build the initial token sequence in `work[]`.
     *
     * For CMOL_TOK_LLAMA (SentencePiece):
     *   • Inject one ▁ dummy prefix before the first input character.
     *   • Replace each ASCII space with ▁.
     *   • Look up each resulting UTF-8 character in the vocab via
     *     binary search.  On miss, emit one <0xNN> byte token per byte.
     * ---------------------------------------------------------------- */
    int32_t work[BPE_WORK_MAX];
    int     w = 0;

    /* Emit one character (given as pointer + byte length) into work[]. */
    /* On vocab miss: emit byte fallback tokens. */
#define EMIT_CHAR(ptr, len)  do {                                       \
    char _cb[8];                                                        \
    memcpy(_cb, (ptr), (size_t)(len));                                  \
    _cb[(len)] = '\0';                                                  \
    int32_t _id = find_token_id(tok, _cb);                              \
    if (_id >= 0) {                                                     \
        if (w < BPE_WORK_MAX) work[w++] = _id;                         \
        else overflowed = 1;                                            \
    } else {                                                            \
        int _b;                                                         \
        for (_b = 0; _b < (len) && !overflowed; _b++) {                \
            char _bt[8];                                                \
            snprintf(_bt, sizeof _bt, "<0x%02x>",                      \
                     (unsigned char)(ptr)[_b]);                         \
            int32_t _bid = find_token_id(tok, _bt);                    \
            if (_bid < 0) _bid = tok->unk_id;                          \
            if (_bid >= 0) {                                            \
                if (w < BPE_WORK_MAX) work[w++] = _bid;                \
                else overflowed = 1;                                    \
            }                                                           \
        }                                                               \
    }                                                                   \
} while (0)

    if (tok->tok_model == CMOL_TOK_GPT2) {
        /* Byte-level BPE: special tokens are matched verbatim; the text between
         * them is split into words and each word is merged on its own. */
        const char *p = text;
        while (*p) {
            size_t  slen;
            int32_t sid = match_special(tok, p, &slen);
            if (sid >= 0) {
                if (n >= out_cap) return CMOL_ERR_TRUNC;
                out[n++] = sid;
                p += slen;
                continue;
            }
            const char *end = p + 1;
            while (*end && match_special(tok, end, &slen) < 0) end++;

            while (p < end) {
                const char *word_end = p + pretok_len(p, end, tok->pre);
                w = 0;
                /* Words longer than the buffer are cut: rare, and harmless. */
                for (; p < word_end && w < BPE_WORK_MAX; p++) {
                    char vtok[5];
                    int  vlen = cp_to_utf8(gpt2_byte_to_cp((unsigned char)*p), vtok);
                    vtok[vlen] = '\0';
                    int32_t id = find_token_id(tok, vtok);
                    if (id < 0) id = tok->unk_id;
                    if (id >= 0) work[w++] = id;
                }
                w = bpe_merge(tok, work, w);
                for (int i = 0; i < w; i++) {
                    if (n >= out_cap) return CMOL_ERR_TRUNC;
                    out[n++] = work[i];
                }
            }
        }
        return n;
    } else {
        /* ----------------------------------------------------------------
         * SentencePiece / Llama-style pre-tokenisation:
         * Inject ▁ dummy prefix; replace spaces with ▁; look up UTF-8 chars.
         *
         * Special token handling: before each character, check if any
         * CMOL_TOKEN_CONTROL token matches verbatim at the current position.
         * If so, emit it directly (bypassing BPE) — this handles ChatML
         * delimiters like <|im_start|> and <|im_end|>.
         * ---------------------------------------------------------------- */
        const char *p = text;

        /* Whether we have injected the ▁ prefix yet (only on first real char) */
        int prefix_done = 0;

        while (*p && !overflowed) {
            /* Try control-token match (greedy longest) at current position. */
            size_t  slen;
            int32_t sid = match_special(tok, p, &slen);
            if (sid >= 0) {
                if (w < BPE_WORK_MAX) work[w++] = sid;
                else overflowed = 1;
                p += slen;
                prefix_done = 0; /* next real text needs a fresh ▁ prefix */
                continue;
            }

            /* Normal character: inject ▁ prefix on first character of segment */
            if (!prefix_done && *p != '\0') {
                EMIT_CHAR(SPIECE_PREFIX, 3);
                prefix_done = 1;
            }

            if (*p == ' ') {
                /* Space → ▁ (already handles segment boundary) */
                EMIT_CHAR(SPIECE_PREFIX, 3);
                p++;
            } else {
                int len = utf8_seqlen((unsigned char)*p);
                EMIT_CHAR(p, len);
                p += len;
            }
        }
    }

#undef EMIT_CHAR

    w = bpe_merge(tok, work, w);

    /* ----------------------------------------------------------------
     * Write merged tokens to `out`.
     * ---------------------------------------------------------------- */
    int trunc = overflowed;
    for (int i = 0; i < w; i++) {
        if (n >= out_cap) { trunc = 1; break; }
        out[n++] = work[i];
    }

    return trunc ? CMOL_ERR_TRUNC : n;
}

/* =========================================================================
 * cmol_tokenizer_decode_token
 * ====================================================================== */

const char *cmol_tokenizer_decode_token(const cmol_tokenizer_t *tok,
                                         int32_t                 token_id) {
    if (!tok || token_id < 0 || token_id >= tok->vocab_size) return NULL;
    /* Prefer decoded form (▁→space, byte tokens expanded). */
    if (tok->decoded_vocab) return tok->decoded_vocab[token_id];
    /* Fallback: raw vocab string (build() not yet called). */
    return tok->vocab ? tok->vocab[token_id] : NULL;
}
