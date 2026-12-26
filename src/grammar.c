/*
 * grammar.c — GBNF grammars: compiling and matching
 * Included by src/cmol.c (unity build); do not compile standalone.
 *
 * The language is llama.cpp's (grammars/README.md there), without token
 * references such as <[1000]>.  Characters become UTF-8 bytes when compiling,
 * so tokens that end in the middle of a character need no special treatment.
 *
 * Compiled form: an array of elem_t.  A rule is a list of alternatives,
 * separated by EL_ALT and closed by EL_END.
 */

#include "grammar.h"

#include <stdio.h>
#include <string.h>

enum { EL_END, EL_ALT, EL_BYTE, EL_SET, EL_RULE };

typedef struct {
    uint8_t  type;
    uint8_t  unused;
    uint16_t val;  /* EL_BYTE: the byte.  EL_SET: index of its 32 bytes in the
                      array.  EL_RULE: index of the rule's first element, or
                      its number while compiling */
} elem_t;

struct cmol_grammar {
    uint32_t start;
    elem_t   el[1];
};

#define SET_ELEMS (32 / (int)sizeof(elem_t))

/* =========================================================================
 * Compiling
 *
 * The caller's buffer holds, from the bottom: finished rules, the sequences
 * being read, free space, and one rule_t per rule growing down from the top.
 * ====================================================================== */

#define GR_MAX_ELEMS  65535
#define GR_MAX_REPEAT 2000
#define GR_MAX_NEST   32
#define GR_MAX_RANGES 64

typedef struct {
    const char *name;     /* in the caller's text; NULL = made by us */
    uint16_t    len;
    uint16_t    first;    /* element, once defined */
    uint8_t     defined, nullable, safe, unused;
} rule_t;

typedef struct {
    elem_t     *el;
    int         n_el;     /* finished                       */
    int         n_tmp;    /* unfinished, right after those  */
    int         max_el;
    rule_t     *top;      /* rule i is top[-1 - i]          */
    int         n_rules;
    int         nest;
    const char *text;     /* being read, for line numbers   */
    const char *pos;
    const char *err;
} gr_t;

static int gr_fail(gr_t *g, const char *why) {
    if (!g->err) g->err = why;
    return 0;
}

static rule_t *gr_rule(gr_t *g, int i) { return g->top - 1 - i; }

static int gr_room(gr_t *g, int elems, int rules) {
    const char *used = (const char *)(g->el + g->n_el + g->n_tmp + elems);
    const char *low  = (const char *)(g->top - g->n_rules - rules);
    if (g->n_el + g->n_tmp + elems > g->max_el || g->n_rules + rules > GR_MAX_ELEMS)
        return gr_fail(g, "grammar too large");
    return used <= low ? 1 : gr_fail(g, "buffer too small");
}

static void gr_push(gr_t *g, int type, int val) {
    elem_t *e;
    if (g->err || !gr_room(g, 1, 0)) return;
    e = &g->el[g->n_el + g->n_tmp++];
    e->type   = (uint8_t)type;
    e->unused = 0;
    e->val    = (uint16_t)val;
}

static void gr_reverse(elem_t *a, int n) {
    int i;
    for (i = 0; i < n / 2; i++) { elem_t t = a[i]; a[i] = a[n - 1 - i]; a[n - 1 - i] = t; }
}

/* Move the unfinished elements from `from` on to the finished ones. */
static int gr_finish(gr_t *g, int from) {
    elem_t *tmp = g->el + g->n_el;
    int     at = g->n_el, n = g->n_tmp - from;
    gr_reverse(tmp, from);
    gr_reverse(tmp + from, n);
    gr_reverse(tmp, g->n_tmp);
    g->n_el  += n;
    g->n_tmp -= n;
    return at;
}

static int gr_new_rule(gr_t *g, const char *name, size_t len) {
    rule_t *r;
    if (g->err || !gr_room(g, 0, 1)) return 0;
    r = gr_rule(g, g->n_rules);
    memset(r, 0, sizeof *r);
    r->name = name;
    r->len  = (uint16_t)len;
    return g->n_rules++;
}

static int gr_named_rule(gr_t *g, const char *name, size_t len) {
    int i;
    for (i = 0; i < g->n_rules; i++) {
        const rule_t *r = gr_rule(g, i);
        if (r->name && r->len == len && !memcmp(r->name, name, len)) return i;
    }
    if (len > 0xFFFF) { gr_fail(g, "name too long"); return 0; }
    return gr_new_rule(g, name, len);
}

/* Close the sequence that began at `from`; it is the whole of rule `id`. */
static void gr_define(gr_t *g, int id, int from) {
    rule_t *r;
    gr_push(g, EL_END, 0);
    if (g->err) return;
    r = gr_rule(g, id);
    r->first   = (uint16_t)gr_finish(g, from);
    r->defined = 1;
}

/* ---- Characters -------------------------------------------------------- */

static void gr_space(gr_t *g, int newlines) {
    const char *p = g->pos;
    if (g->err) return;
    for (;;) {
        if (*p == '#') while (*p && *p != '\n' && *p != '\r') p++;
        else if (*p == ' ' || *p == '\t' || (newlines && (*p == '\n' || *p == '\r'))) p++;
        else break;
    }
    g->pos = p;
}

static int gr_is_word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
}

static uint32_t gr_hex(gr_t *g, int digits) {
    uint32_t v = 0;
    for (; digits > 0; digits--, g->pos++) {
        char c = *g->pos;
        int  d = c >= '0' && c <= '9' ? c - '0'
               : c >= 'a' && c <= 'f' ? c - 'a' + 10
               : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) { gr_fail(g, "bad \\x, \\u or \\U escape"); return 0; }
        v = v << 4 | (uint32_t)d;
    }
    return v;
}

/* One character of a string or class, as a code point. */
static uint32_t gr_char(gr_t *g) {
    const unsigned char *p = (const unsigned char *)g->pos;
    uint32_t c = *p;
    int      n, i;
    if (c == '\\') {
        g->pos += 2;
        switch (p[1]) {
        case 'x': return gr_hex(g, 2);
        case 'u': return gr_hex(g, 4);
        case 'U':
            c = gr_hex(g, 8);
            if (c > 0x10FFFF) gr_fail(g, "no such character");
            return c;
        case 't': return '\t';
        case 'r': return '\r';
        case 'n': return '\n';
        case '\\': case '"': case '[': case ']': return p[1];
        default: g->pos -= 2; gr_fail(g, "unknown escape"); return 0;
        }
    }
    n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3
      : c >= 0xF0 && c < 0xF5 ? 4 : 0;
    if (n > 1) c &= 0x7Fu >> n;
    for (i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) { n = 0; break; }
        c = c << 6 | (p[i] & 0x3Fu);
    }
    if (n == 0) { gr_fail(g, "not valid UTF-8"); return 0; }
    g->pos += n;
    return c;
}

static int gr_utf8(uint32_t c, uint8_t out[4]) {
    int n = c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4, i;
    if (n == 1) { out[0] = (uint8_t)c; return 1; }
    for (i = n - 1; i > 0; i--, c >>= 6) out[i] = (uint8_t)(0x80 | (c & 0x3F));
    out[0] = (uint8_t)((0xF00u >> n & 0xFF) | c);
    return n;
}

static void gr_push_set(gr_t *g, const uint8_t bits[32]) {
    int from, i;
    if (g->err || !gr_room(g, SET_ELEMS + 1, 0)) return;
    from = g->n_tmp;
    for (i = 0; i < SET_ELEMS; i++) gr_push(g, EL_END, 0);
    memcpy(g->el + g->n_el + from, bits, 32);
    i = gr_finish(g, from);
    gr_push(g, EL_SET, i);
}

static void set_range(uint8_t bits[32], int lo, int hi) {
    for (; lo <= hi; lo++) bits[lo >> 3] |= (uint8_t)(1 << (lo & 7));
}

/* Alternatives for the characters lo..hi, all above 0x7F: split until every
 * byte of the encoding covers a range of its own. */
static void gr_wide_range(gr_t *g, uint32_t lo, uint32_t hi) {
    static const uint32_t ends[] = { 0x7FF, 0xFFFF };
    uint8_t a[4], b[4], bits[32];
    int     i, n;
    if (g->err) return;
    for (i = 0; i < 2; i++)
        if (lo <= ends[i] && hi > ends[i]) {
            gr_wide_range(g, lo, ends[i]);
            gr_wide_range(g, ends[i] + 1, hi);
            return;
        }
    for (i = 1; i < 4; i++) {
        uint32_t m = ((uint32_t)1 << (6 * i)) - 1;
        if ((lo & ~m) == (hi & ~m)) break;
        if (lo & m) {
            gr_wide_range(g, lo, lo | m);
            gr_wide_range(g, (lo | m) + 1, hi);
            return;
        }
        if ((hi & m) != m) {
            gr_wide_range(g, lo, (hi & ~m) - 1);
            gr_wide_range(g, hi & ~m, hi);
            return;
        }
    }
    n = gr_utf8(lo, a);
    gr_utf8(hi, b);
    gr_push(g, EL_ALT, 0);
    for (i = 0; i < n; i++) {
        memset(bits, 0, sizeof bits);
        set_range(bits, a[i], b[i]);
        gr_push_set(g, bits);
    }
}

typedef struct { uint32_t lo, hi; } range_t;

/* One element for a set of characters.  Sorts r[]. */
static void gr_push_class(gr_t *g, range_t *r, int n, int negate) {
    uint8_t  bits[32] = { 0 };
    uint32_t next = 0;
    int      i, j, wide = 0, id = 0, from = g->n_tmp;

    for (i = 1; i < n; i++)
        for (j = i; j > 0 && r[j].lo < r[j - 1].lo; j--) {
            range_t t = r[j]; r[j] = r[j - 1]; r[j - 1] = t;
        }
    /* Pass 0: single bytes, and is there anything else?  Pass 1: the rest. */
    for (j = 0; j < 2 && !g->err; j++) {
        if (j == 1) {
            if (!wide) { gr_push_set(g, bits); return; }
            id = gr_new_rule(g, NULL, 0);
            gr_push_set(g, bits); /* may be empty: then it never matches */
        }
        for (i = 0, next = 0; i <= n; i++) {
            uint32_t lo, hi;
            if (negate) { /* the gaps */
                lo = next;
                hi = i < n ? r[i].lo - 1 : 0x10FFFF;
                if (i < n && r[i].lo <= next) { /* no gap */
                    if (r[i].hi + 1 > next) next = r[i].hi + 1;
                    continue;
                }
                if (i < n) next = r[i].hi + 1;
            } else {
                if (i == n) break;
                lo = r[i].lo > next ? r[i].lo : next; /* ranges may overlap */
                hi = r[i].hi;
                if (hi + 1 > next) next = hi + 1;
            }
            if (lo > hi) continue;
            if (j == 0) {
                if (lo < 0x80) set_range(bits, (int)lo, hi < 0x80 ? (int)hi : 0x7F);
                if (hi >= 0x80) wide = 1;
            } else if (hi >= 0x80) {
                gr_wide_range(g, lo < 0x80 ? 0x80 : lo, hi);
            }
        }
    }
    gr_define(g, id, from);
    gr_push(g, EL_RULE, id);
}

static void gr_class(gr_t *g) {
    range_t r[GR_MAX_RANGES + 1];
    int     n = 0, negate = 0;
    g->pos++;
    if (*g->pos == '^') { negate = 1; g->pos++; }
    while (!g->err && *g->pos != ']') {
        if (!*g->pos)           { gr_fail(g, "[ without ]"); return; }
        if (n == GR_MAX_RANGES) { gr_fail(g, "too many ranges in [ ]"); return; }
        r[n].lo = r[n].hi = gr_char(g);
        if (!g->err && *g->pos == '-' && g->pos[1] != ']') {
            g->pos++;
            if (!*g->pos) { gr_fail(g, "[ without ]"); return; }
            r[n].hi = gr_char(g);
            if (r[n].hi < r[n].lo) { gr_fail(g, "range is backwards"); return; }
        }
        n++;
    }
    if (g->err) return;
    if (n == 0 && !negate) { gr_fail(g, "[] matches nothing"); return; }
    if (negate) { r[n].lo = 0xD800; r[n].hi = 0xDFFF; n++; } /* not characters */
    gr_push_class(g, r, n, negate);
    g->pos++;
}

/* ---- Sequences --------------------------------------------------------- */

static void gr_copy(gr_t *g, int from, int n) {
    int i;
    for (i = 0; i < n && !g->err; i++) {
        elem_t e = g->el[g->n_el + from + i];
        gr_push(g, e.type, e.val);
    }
}

/* The elements from `sym` on, repeated min to max times (max < 0: no limit).
 *   S{2,4} -> S S R1    R1 ::= S R2 |    R2 ::= S |
 *   S{1,}  -> S R       R  ::= S R |                       */
static void gr_repeat(gr_t *g, int sym, int min, int max) {
    int n = g->n_tmp - sym, id = -1, i;
    int n_opt = max < 0 ? 1 : max - min;
    if (n == 0)                  { gr_fail(g, "nothing to repeat"); return; }
    if (max >= 0 && max < min)   { gr_fail(g, "{m,n} is backwards"); return; }
    for (i = 0; i < n_opt && !g->err; i++) {
        int from = g->n_tmp, prev = id;
        id = gr_new_rule(g, NULL, 0);
        gr_copy(g, sym, n);
        if (max < 0)       gr_push(g, EL_RULE, id);
        else if (prev >= 0) gr_push(g, EL_RULE, prev);
        gr_push(g, EL_ALT, 0);
        gr_define(g, id, from);
    }
    if (min == 0) g->n_tmp = sym;
    for (i = 1; i < min && !g->err; i++) gr_copy(g, sym, n);
    if (id >= 0) gr_push(g, EL_RULE, id);
}

static int gr_number(gr_t *g, int nested) {
    int v = 0;
    if (*g->pos < '0' || *g->pos > '9') { gr_fail(g, "number expected in { }"); return 0; }
    for (; *g->pos >= '0' && *g->pos <= '9'; g->pos++) {
        v = v * 10 + (*g->pos - '0');
        if (v > GR_MAX_REPEAT) { gr_fail(g, "too many repetitions"); return 0; }
    }
    gr_space(g, nested);
    return v;
}

static void gr_alternatives(gr_t *g, int nested) {
    int sym = g->n_tmp; /* start of the last symbol, for * + ? {} */
    while (!g->err) {
        char c = *g->pos;
        if (c == '|') {
            gr_push(g, EL_ALT, 0);
            sym = g->n_tmp;
            g->pos++;
            gr_space(g, 1);
            continue;
        }
        if (c == '"') {
            sym = g->n_tmp;
            for (g->pos++; !g->err && *g->pos != '"'; ) {
                uint8_t b[4];
                int     i, n;
                if (!*g->pos) { gr_fail(g, "\" without closing \""); return; }
                n = gr_utf8(gr_char(g), b);
                for (i = 0; i < n; i++) gr_push(g, EL_BYTE, b[i]);
            }
            g->pos++;
        } else if (c == '[') {
            sym = g->n_tmp;
            gr_class(g);
        } else if (c == '.') {
            range_t r[1] = { { 0xD800, 0xDFFF } };
            sym = g->n_tmp;
            gr_push_class(g, r, 1, 1);
            g->pos++;
        } else if (gr_is_word(c)) {
            const char *name = g->pos;
            while (gr_is_word(*g->pos)) g->pos++;
            sym = g->n_tmp;
            gr_push(g, EL_RULE, gr_named_rule(g, name, (size_t)(g->pos - name)));
        } else if (c == '(') {
            int from = g->n_tmp, id;
            if (++g->nest > GR_MAX_NEST) { gr_fail(g, "too many nested ( )"); return; }
            id = gr_new_rule(g, NULL, 0);
            g->pos++;
            gr_space(g, 1);
            gr_alternatives(g, 1);
            if (!g->err && *g->pos != ')') { gr_fail(g, "( without )"); return; }
            g->nest--;
            gr_define(g, id, from);
            sym = g->n_tmp;
            gr_push(g, EL_RULE, id);
            g->pos++;
        } else if (c == '*' || c == '+' || c == '?') {
            gr_repeat(g, sym, c == '+', c == '?' ? 1 : -1);
            sym = g->n_tmp;
            g->pos++;
        } else if (c == '{') {
            int min, max;
            g->pos++;
            gr_space(g, nested);
            min = max = gr_number(g, nested);
            if (!g->err && *g->pos == ',') {
                g->pos++;
                gr_space(g, nested);
                max = *g->pos == '}' ? -1 : gr_number(g, nested);
            }
            if (!g->err && *g->pos != '}') gr_fail(g, "{ without }");
            if (!g->err) gr_repeat(g, sym, min, max);
            sym = g->n_tmp;
            g->pos++;
        } else if (c == '<' || c == '!') {
            gr_fail(g, "token references aren't supported: write \"<think>\" in quotes");
        } else {
            break;
        }
        if (!g->err) gr_space(g, nested);
    }
}

static void gr_parse(gr_t *g, const char *text) {
    g->text = g->pos = text;
    gr_space(g, 1);
    while (!g->err && *g->pos) { /* after an error pos may be past the end */
        const char *name = g->pos;
        int id;
        while (gr_is_word(*g->pos)) g->pos++;
        if (g->pos == name) { gr_fail(g, "rule name expected"); return; }
        id = gr_named_rule(g, name, (size_t)(g->pos - name));
        if (g->err) return;
        if (gr_rule(g, id)->defined) { g->pos = name; gr_fail(g, "rule defined twice"); return; }
        gr_space(g, 0);
        if (strncmp(g->pos, "::=", 3) != 0) { gr_fail(g, "::= expected"); return; }
        g->pos += 3;
        gr_space(g, 1);
        gr_alternatives(g, 0);
        if (!g->err && *g->pos && *g->pos != '\n' && *g->pos != '\r')
            gr_fail(g, "unexpected character");
        gr_define(g, id, 0);
        gr_space(g, 1);
    }
}

/* ---- Checks ------------------------------------------------------------ */

/* One round over all rules.  what = 0: find rules that can match nothing.
 * what = 1: find rules that are safe, i.e. can't reach themselves again
 * without reading a byte.  Returns whether anything changed. */
static int gr_sweep(gr_t *g, int what) {
    int i, changed = 0;
    for (i = 0; i < g->n_rules; i++) {
        rule_t       *r  = gr_rule(g, i);
        const elem_t *e  = g->el + r->first;
        int           ok = what; /* any alternative / all alternatives */
        if (what ? r->safe : r->nullable) continue;
        for (;; e++) {
            int empty = 1;
            for (; e->type > EL_ALT; e++) {
                const rule_t *ref = e->type == EL_RULE ? gr_rule(g, e->val) : NULL;
                if (what && empty && ref && !ref->safe) ok = 0;
                if (!ref || !ref->nullable) empty = 0;
            }
            if (!what && empty) ok = 1;
            if (e->type == EL_END) break;
        }
        if (!ok) continue;
        if (what) r->safe = 1; else r->nullable = 1;
        changed = 1;
    }
    return changed;
}

/* From an unsafe rule to one in the loop itself, preferably with a name. */
static const rule_t *gr_find_loop(gr_t *g, int i) {
    int step;
    for (step = 0; step < 2 * g->n_rules; step++) {
        const elem_t *e = g->el + gr_rule(g, i)->first;
        if (step >= g->n_rules && gr_rule(g, i)->name) break;
        for (;; e++) { /* the first unsafe rule at the start of an alternative */
            while (e->type == EL_RULE && gr_rule(g, e->val)->safe && gr_rule(g, e->val)->nullable) e++;
            if (e->type == EL_RULE && !gr_rule(g, e->val)->safe) break;
            while (e->type > EL_ALT) e++;
            if (e->type == EL_END) return gr_rule(g, i);
        }
        i = e->val;
    }
    return gr_rule(g, i);
}

static const cmol_grammar_t *gr_link(gr_t *g, struct cmol_grammar *out, const char *start,
                                     const rule_t **bad) {
    int i, first = -1;
    for (i = 0; i < g->n_rules; i++) {
        const rule_t *r = gr_rule(g, i);
        if (!r->defined) { *bad = r; g->err = "rule isn't defined"; return NULL; }
        if (r->name && r->len == strlen(start) && !memcmp(r->name, start, r->len)) first = i;
    }
    if (first < 0) { g->err = "no start rule"; return NULL; }
    while (gr_sweep(g, 0)) {}
    while (gr_sweep(g, 1)) {}
    for (i = 0; i < g->n_rules; i++) {
        if (gr_rule(g, i)->safe) continue;
        *bad   = gr_find_loop(g, i);
        g->err = "rule can repeat itself without reading anything";
        return NULL;
    }
    for (i = 0; i < g->n_rules; i++) {
        elem_t *e = g->el + gr_rule(g, i)->first;
        for (; e->type != EL_END; e++)
            if (e->type == EL_RULE) e->val = gr_rule(g, e->val)->first;
    }
    out->start = gr_rule(g, first)->first;
    return out;
}

const cmol_grammar_t *cmol_grammar_compile(const char *rules, const char *more,
                                           const char *start, void *buf, size_t cap,
                                           char *msg, size_t msg_cap) {
    gr_t                  g;
    const cmol_grammar_t *out = NULL;
    const rule_t         *bad = NULL;
    uintptr_t             lo  = ((uintptr_t)buf + 7) & ~(uintptr_t)7;
    uintptr_t             hi  = ((uintptr_t)buf + cap) & ~(uintptr_t)7;

    if (msg && msg_cap) msg[0] = '\0';
    memset(&g, 0, sizeof g);
    if (!rules || !buf) g.err = "NULL argument";
    else if (hi <= lo || hi - lo < sizeof(struct cmol_grammar)) g.err = "buffer too small";
    else {
        g.el     = ((struct cmol_grammar *)lo)->el;
        g.max_el = GR_MAX_ELEMS;
        g.top    = (rule_t *)hi;
        gr_parse(&g, rules);
        if (more && !g.err) gr_parse(&g, more);
        if (!g.err) {
            g.text = NULL;
            out = gr_link(&g, (struct cmol_grammar *)lo, start ? start : "root", &bad);
        }
    }
    if (g.err && msg && msg_cap) {
        if (g.text) {
            const char *p;
            int line = 1;
            for (p = g.text; p < g.pos && *p; p++) line += *p == '\n';
            snprintf(msg, msg_cap, "line %d: %s", line, g.err);
        } else if (bad && bad->name) {
            snprintf(msg, msg_cap, "%.*s: %s", (int)bad->len, bad->name, g.err);
        } else {
            snprintf(msg, msg_cap, "%s%s", bad ? "a ( )* or similar: " : "", g.err);
        }
    }
    return out;
}

/* =========================================================================
 * Matching
 * ====================================================================== */

/* Add a stack: `at`, plus `next` on top of it unless that is an empty
 * sequence.  Duplicates and stacks that don't fit are left out. */
static void add_stack(const cmol_grammar_t *g, cmol_grammar_state_t *st,
                      const uint16_t *at, int depth, int next) {
    int       i, full = g->el[next].type > EL_ALT;
    int       n   = depth + full;
    size_t    len = (size_t)depth * sizeof *at;
    uint16_t *to  = st->at[st->n < CMOL_GRAMMAR_STACKS ? st->n : 0];

    if (n == 0) { st->done = 1; return; }
    if (n > CMOL_GRAMMAR_DEPTH) return;
    for (i = 0; i < st->n; i++)
        if (st->depth[i] == n && (!len || !memcmp(st->at[i], at, len)) &&
            (!full || st->at[i][depth] == next)) return;
    if (st->n == CMOL_GRAMMAR_STACKS) return;
    if (len) memcpy(to, at, len);
    if (full) to[depth] = (uint16_t)next;
    st->depth[st->n++] = (uint8_t)n;
}

/* Bring the top of every stack to a byte or byte set.  Ends because the
 * compiler refuses rules that reach themselves without reading anything. */
static void expand(const cmol_grammar_t *g, cmol_grammar_state_t *st) {
    int i = 0;
    while (i < st->n) {
        uint16_t      at[CMOL_GRAMMAR_DEPTH];
        int           depth = st->depth[i], top = st->at[i][depth - 1];
        const elem_t *e;
        if (g->el[top].type != EL_RULE) { i++; continue; }

        /* Take the stack out ... */
        memcpy(at, st->at[i], (size_t)depth * sizeof *at);
        st->n--;
        st->depth[i] = st->depth[st->n];
        memmove(st->at[i], st->at[st->n], st->depth[i] * sizeof *at);

        /* ... and put one back for each alternative of the rule. */
        if (g->el[top + 1].type > EL_ALT) at[depth - 1]++; /* return there */
        else depth--;
        for (e = &g->el[g->el[top].val];; e++) {
            add_stack(g, st, at, depth, (int)(e - g->el));
            while (e->type > EL_ALT) e++;
            if (e->type == EL_END) break;
        }
    }
}

void cmol_grammar_start(const cmol_grammar_t *g, cmol_grammar_state_t *st) {
    const elem_t *e = &g->el[g->start];
    st->n = st->done = 0;
    for (;; e++) {
        add_stack(g, st, NULL, 0, (int)(e - g->el));
        while (e->type > EL_ALT) e++;
        if (e->type == EL_END) break;
    }
    expand(g, st);
}

static int has_byte(const cmol_grammar_t *g, const elem_t *e, uint8_t b, int literal) {
    const uint8_t *bits;
    if (e->type == EL_BYTE) return e->val == b;
    if (literal) return 0;
    bits = (const uint8_t *)&g->el[e->val];
    return bits[b >> 3] >> (b & 7) & 1;
}

int cmol_grammar_read(const cmol_grammar_t *g, const cmol_grammar_state_t *from,
                      cmol_grammar_state_t *to, const char *text, int literal) {
    cmol_grammar_state_t tmp[2];
    const char          *p;
    int                  i, k = 0;

    for (p = text; *p; p++) {
        cmol_grammar_state_t *next = &tmp[k];
        next->n = next->done = 0;
        for (i = 0; i < from->n; i++) {
            int depth = from->depth[i], top = from->at[i][depth - 1];
            if (has_byte(g, &g->el[top], (uint8_t)*p, literal))
                add_stack(g, next, from->at[i], depth - 1, top + 1);
        }
        expand(g, next);
        if (next->n == 0 && !(next->done && !p[1])) return 0;
        from = next;
        k ^= 1;
    }
    if (to && to != from) {
        to->n    = from->n;
        to->done = from->done;
        memcpy(to->depth, from->depth, (size_t)from->n);
        memcpy(to->at, from->at, (size_t)from->n * sizeof to->at[0]);
    }
    return 1;
}

void cmol_grammar_first(const cmol_grammar_t *g, const cmol_grammar_state_t *st,
                        uint8_t bits[32]) {
    int i, j;
    memset(bits, 0, 32);
    for (i = 0; i < st->n; i++) {
        const elem_t *e = &g->el[st->at[i][st->depth[i] - 1]];
        if (e->type == EL_BYTE) bits[e->val >> 3] |= (uint8_t)(1 << (e->val & 7));
        else for (j = 0; j < 32; j++) bits[j] |= ((const uint8_t *)&g->el[e->val])[j];
    }
}

int cmol_grammar_match(const cmol_grammar_t *g, const char *text) {
    cmol_grammar_state_t st;
    if (!g || !text) return (int)CMOL_ERR_ARGS;
    cmol_grammar_start(g, &st);
    if (!cmol_grammar_read(g, &st, &st, text, 0)) return CMOL_MATCH_NO;
    return st.done ? CMOL_MATCH_FULL : CMOL_MATCH_START;
}
