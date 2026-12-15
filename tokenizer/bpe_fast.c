/*
 * bpe_fast.c — C-accelerated BPE tokenizer hot loops.
 *
 * Three exported functions:
 *   bpe_best_pair()       — count all adjacent pairs, return the most frequent
 *   bpe_apply_merge()     — merge a token pair in-place across the corpus
 *   bpe_apply_all_merges()— apply ALL merge rules to a single word (for encoding)
 *
 * Corpus buffer format:
 *   Tokens are null-separated within words, words separated by \x01 sentinel.
 *   "h\0e\0l\0l\0o\0 \0\x01w\0o\0r\0l\0d\0 \0\x01..."
 *   A parallel int64_t array holds the frequency of each word.
 *
 * Build:
 *   gcc -shared -fPIC -O2 -Wall -std=c11 -o bpe_fast.so bpe_fast.c
 *
 * Test:
 *   gcc -DTEST_MAIN -O2 -Wall -std=c11 -o bpe_test bpe_fast.c && ./bpe_test
 */

#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#define WORD_SEP '\x01'

/* ================================================================
 * Hash table for pair counting
 * ================================================================ */

/* String pool: stores unique token strings contiguously */
typedef struct {
    char    *data;
    int64_t  used;
    int64_t  cap;
} StrPool;

static void pool_init(StrPool *p, int64_t cap) {
    p->data = (char *)malloc(cap);
    p->used = 0;
    p->cap  = cap;
}

static int64_t pool_add(StrPool *p, const char *s, int64_t len) {
    if (p->used + len + 1 > p->cap) {
        p->cap = (p->cap + len + 1) * 2;
        p->data = (char *)realloc(p->data, p->cap);
    }
    int64_t off = p->used;
    memcpy(p->data + off, s, len);
    p->data[off + len] = '\0';
    p->used += len + 1;
    return off;
}

static void pool_free(StrPool *p) {
    free(p->data);
    p->data = NULL;
    p->used = p->cap = 0;
}

/* Pair entry in the hash table */
typedef struct {
    uint64_t hash;
    int64_t  left_off;   /* offset into string pool (-1 = empty) */
    int64_t  right_off;
    int64_t  count;
} PairEntry;

typedef struct {
    PairEntry *entries;
    int64_t    capacity;
    int64_t    used;
    StrPool    pool;
} PairMap;

static uint64_t fnv1a_pair(const char *s1, int64_t len1,
                           const char *s2, int64_t len2) {
    uint64_t h = 14695981039346656037ULL;
    for (int64_t i = 0; i < len1; i++) {
        h ^= (uint8_t)s1[i];
        h *= 1099511628211ULL;
    }
    h ^= 0xFF;
    h *= 1099511628211ULL;
    for (int64_t i = 0; i < len2; i++) {
        h ^= (uint8_t)s2[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void pairmap_init(PairMap *m, int64_t est_pairs) {
    /* Size to ~2x estimated pairs for good load factor */
    m->capacity = est_pairs * 2;
    if (m->capacity < 256) m->capacity = 256;
    m->entries = (PairEntry *)calloc(m->capacity, sizeof(PairEntry));
    for (int64_t i = 0; i < m->capacity; i++)
        m->entries[i].left_off = -1;
    m->used = 0;
    pool_init(&m->pool, est_pairs * 16);
}

static void pairmap_add(PairMap *m, const char *left, int64_t left_len,
                        const char *right, int64_t right_len, int64_t count) {
    uint64_t h = fnv1a_pair(left, left_len, right, right_len);
    int64_t idx = (int64_t)(h % (uint64_t)m->capacity);

    while (1) {
        PairEntry *e = &m->entries[idx];
        if (e->left_off == -1) {
            /* Empty slot — insert */
            e->hash = h;
            e->left_off = pool_add(&m->pool, left, left_len);
            e->right_off = pool_add(&m->pool, right, right_len);
            e->count = count;
            m->used++;

            /* Rehash if load > 0.7 */
            if (m->used * 10 > m->capacity * 7) {
                int64_t old_cap = m->capacity;
                PairEntry *old = m->entries;
                m->capacity *= 2;
                m->entries = (PairEntry *)calloc(m->capacity, sizeof(PairEntry));
                for (int64_t i = 0; i < m->capacity; i++)
                    m->entries[i].left_off = -1;
                m->used = 0;
                for (int64_t i = 0; i < old_cap; i++) {
                    if (old[i].left_off != -1) {
                        int64_t ni = (int64_t)(old[i].hash % (uint64_t)m->capacity);
                        while (m->entries[ni].left_off != -1)
                            ni = (ni + 1) % m->capacity;
                        m->entries[ni] = old[i];
                        m->used++;
                    }
                }
                free(old);
            }
            return;
        }
        if (e->hash == h) {
            /* Check actual strings match */
            const char *el = m->pool.data + e->left_off;
            const char *er = m->pool.data + e->right_off;
            if ((int64_t)strlen(el) == left_len &&
                (int64_t)strlen(er) == right_len &&
                memcmp(el, left, left_len) == 0 &&
                memcmp(er, right, right_len) == 0) {
                e->count += count;
                return;
            }
        }
        idx = (idx + 1) % m->capacity;
    }
}

static void pairmap_free(PairMap *m) {
    free(m->entries);
    pool_free(&m->pool);
    m->entries = NULL;
    m->capacity = m->used = 0;
}

/* ================================================================
 * Token iteration helpers
 * ================================================================ */

/* Get length of a null-terminated token at position p */
static inline int64_t token_len(const char *p) {
    const char *s = p;
    while (*s != '\0') s++;
    return s - p;
}

/* Advance past one null-terminated token, return pointer to next */
static inline const char *next_token(const char *p) {
    while (*p != '\0') p++;
    return p + 1; /* skip the null */
}

/* ================================================================
 * Exported function 1: bpe_best_pair
 *
 * Counts all adjacent token pairs in the corpus, returns the most frequent.
 * ================================================================ */
int64_t bpe_best_pair(
    const char *corpus_buf, int64_t corpus_len,
    const int64_t *freq_arr, int64_t n_words,
    char *out_left, char *out_right, int64_t out_buf_size)
{
    if (corpus_len <= 0 || n_words <= 0) return 0;

    PairMap map;
    pairmap_init(&map, n_words * 4);

    /* Walk through each word */
    const char *p = corpus_buf;
    const char *end = corpus_buf + corpus_len;
    int64_t word_idx = 0;

    while (p < end && word_idx < n_words) {
        int64_t freq = freq_arr[word_idx];

        /* First token of this word */
        if (p >= end || *p == WORD_SEP) {
            if (p < end) p++; /* skip separator */
            word_idx++;
            continue;
        }

        const char *prev = p;
        int64_t prev_len = token_len(prev);
        p = next_token(p);

        /* Iterate remaining tokens in this word */
        while (p < end && *p != WORD_SEP) {
            const char *cur = p;
            int64_t cur_len = token_len(cur);

            pairmap_add(&map, prev, prev_len, cur, cur_len, freq);

            prev = cur;
            prev_len = cur_len;
            p = next_token(p);
        }

        if (p < end && *p == WORD_SEP) p++; /* skip word separator */
        word_idx++;
    }

    /* Find the pair with maximum count (tie-break: lexicographic order) */
    int64_t best_count = 0;
    int64_t best_idx = -1;
    for (int64_t i = 0; i < map.capacity; i++) {
        if (map.entries[i].left_off == -1) continue;
        int64_t cnt = map.entries[i].count;
        if (cnt > best_count) {
            best_count = cnt;
            best_idx = i;
        } else if (cnt == best_count && best_idx >= 0) {
            /* Tie-break: compare concatenated pair strings (left+right) */
            const char *cl = map.pool.data + map.entries[i].left_off;
            const char *cr = map.pool.data + map.entries[i].right_off;
            const char *bl = map.pool.data + map.entries[best_idx].left_off;
            const char *br = map.pool.data + map.entries[best_idx].right_off;
            /* Build concat strings for comparison */
            int64_t cl_len = (int64_t)strlen(cl), cr_len = (int64_t)strlen(cr);
            int64_t bl_len = (int64_t)strlen(bl), br_len = (int64_t)strlen(br);
            int64_t c_total = cl_len + cr_len;
            int64_t b_total = bl_len + br_len;
            /* Compare char-by-char of the concatenation */
            int64_t min_len = c_total < b_total ? c_total : b_total;
            int is_smaller = 0;
            for (int64_t k = 0; k < min_len; k++) {
                char cc = k < cl_len ? cl[k] : cr[k - cl_len];
                char bc = k < bl_len ? bl[k] : br[k - bl_len];
                if (cc < bc) { is_smaller = 1; break; }
                if (cc > bc) { break; }
            }
            if (!is_smaller && c_total < b_total) is_smaller = 1;
            if (is_smaller) best_idx = i;
        }
    }

    if (best_idx >= 0 && best_count > 0) {
        const char *bl = map.pool.data + map.entries[best_idx].left_off;
        const char *br = map.pool.data + map.entries[best_idx].right_off;
        int64_t ll = (int64_t)strlen(bl);
        int64_t rl = (int64_t)strlen(br);
        if (ll < out_buf_size && rl < out_buf_size) {
            memcpy(out_left, bl, ll + 1);
            memcpy(out_right, br, rl + 1);
        } else {
            best_count = 0;
        }
    }

    pairmap_free(&map);
    return best_count;
}

/* ================================================================
 * Exported function 2: bpe_apply_merge
 *
 * Merge all occurrences of (left, right) into a single token in the corpus.
 * Done in-place — always shrinks or preserves buffer length.
 * Returns the new corpus length.
 * ================================================================ */
int64_t bpe_apply_merge(
    char *corpus_buf, int64_t corpus_len,
    const char *merge_left, const char *merge_right)
{
    int64_t ml = (int64_t)strlen(merge_left);
    int64_t mr = (int64_t)strlen(merge_right);

    /* Build merged token string: left + right */
    int64_t merged_len = ml + mr;
    char *merged = (char *)malloc(merged_len + 1);
    memcpy(merged, merge_left, ml);
    memcpy(merged + ml, merge_right, mr);
    merged[merged_len] = '\0';

    char *read = corpus_buf;
    char *write = corpus_buf;
    char *end = corpus_buf + corpus_len;

    while (read < end) {
        if (*read == WORD_SEP) {
            *write++ = *read++;
            continue;
        }

        /* Read current token */
        char *tok_start = read;
        int64_t tl = token_len(read);

        /* Check if this token matches merge_left and next matches merge_right */
        const char *next_p = read + tl + 1; /* skip past null */
        int matched = 0;

        if (tl == ml && memcmp(read, merge_left, ml) == 0 &&
            next_p < end && *next_p != WORD_SEP) {
            int64_t next_len = token_len(next_p);
            if (next_len == mr && memcmp(next_p, merge_right, mr) == 0) {
                /* Match! Write merged token */
                memcpy(write, merged, merged_len);
                write += merged_len;
                *write++ = '\0';
                read = (char *)next_p + next_len + 1; /* skip both tokens */
                matched = 1;
            }
        }

        if (!matched) {
            /* Copy token as-is */
            if (write != tok_start) {
                memmove(write, tok_start, tl + 1);
            }
            write += tl + 1;
            read = tok_start + tl + 1;
        }
    }

    free(merged);
    return write - corpus_buf;
}

/* ================================================================
 * Exported function 3: bpe_apply_all_merges
 *
 * Apply ALL merge rules to a single word's token list.
 * Used for encoding — one C call per word instead of N Python calls.
 * Returns byte length written to out_buf.
 * ================================================================ */
int64_t bpe_apply_all_merges(
    const char *tokens_buf, int64_t tokens_len,
    const char *merges_buf, int64_t merges_len __attribute__((unused)),
    int64_t n_merges,
    char *out_buf, int64_t out_buf_size)
{
    if (tokens_len <= 0 || n_merges <= 0) {
        if (tokens_len > 0 && tokens_len <= out_buf_size) {
            memcpy(out_buf, tokens_buf, tokens_len);
            return tokens_len;
        }
        return 0;
    }

    /* Use two buffers and ping-pong between them */
    char *buf_a = (char *)malloc(out_buf_size);
    char *buf_b = (char *)malloc(out_buf_size);
    memcpy(buf_a, tokens_buf, tokens_len);
    int64_t cur_len = tokens_len;
    char *cur = buf_a;
    char *tmp = buf_b;

    /* Walk through merge rules */
    const char *mp = merges_buf;
    for (int64_t m = 0; m < n_merges; m++) {
        /* Read left token from merges_buf */
        const char *left = mp;
        int64_t ll = (int64_t)strlen(left);
        mp += ll + 1;
        /* Read right token */
        const char *right = mp;
        int64_t rl = (int64_t)strlen(right);
        mp += rl + 1;

        int64_t merged_len = ll + rl;

        /* Count tokens to see if merge is even possible (need >= 2 tokens) */
        /* Quick scan: if the buffer has no null bytes before end, it's a single token */
        int has_pair = 0;
        {
            const char *s = cur;
            const char *e = cur + cur_len;
            while (s < e) {
                if (*s == '\0' && s + 1 < e) { has_pair = 1; break; }
                s++;
            }
        }
        if (!has_pair) continue;

        /* Apply this merge: scan cur, write to tmp */
        char *rp = cur;
        char *rend = cur + cur_len;
        char *wp = tmp;

        while (rp < rend) {
            int64_t tl = token_len(rp);
            const char *np = rp + tl + 1;

            /* Check for pair match */
            if (tl == ll && memcmp(rp, left, ll) == 0 && np < rend) {
                int64_t nl = token_len(np);
                if (nl == rl && memcmp(np, right, rl) == 0) {
                    /* Merge: write concatenated token */
                    memcpy(wp, left, ll);
                    memcpy(wp + ll, right, rl);
                    wp += merged_len;
                    *wp++ = '\0';
                    rp = (char *)np + nl + 1;
                    continue;
                }
            }

            /* No match — copy token as-is */
            memcpy(wp, rp, tl + 1);
            wp += tl + 1;
            rp += tl + 1;
        }

        cur_len = wp - tmp;

        /* Swap buffers */
        char *swap = cur;
        cur = tmp;
        tmp = swap;
    }

    /* Copy result to out_buf */
    if (cur_len <= out_buf_size) {
        memcpy(out_buf, cur, cur_len);
    }

    free(buf_a);
    free(buf_b);
    return cur_len;
}


/* ================================================================
 * Exported function 4: bpe_encode_batch
 *
 * Encode an entire text: split into words (char-level), apply all merges,
 * return all resulting tokens in one buffer.
 *
 * Input:
 *   words_buf: all words concatenated, each word is chars separated by \0,
 *              words separated by \x02
 *   words_len: byte length
 *   merges_buf: merge rules (left\0right\0left\0right\0...)
 *   n_merges: number of merge pairs
 *
 * Output:
 *   out_buf: resulting tokens separated by \0, words separated by \x02
 *   Returns byte length written
 * ================================================================ */
int64_t bpe_encode_batch(
    const char *words_buf, int64_t words_len,
    const char *merges_buf, int64_t n_merges,
    char *out_buf, int64_t out_buf_size)
{
    if (words_len <= 0 || n_merges <= 0) {
        if (words_len > 0 && words_len <= out_buf_size) {
            memcpy(out_buf, words_buf, words_len);
            return words_len;
        }
        return 0;
    }

    /* Allocate work buffers for one word at a time */
    int64_t max_word_buf = 65536;
    char *buf_a = (char *)malloc(max_word_buf);
    char *buf_b = (char *)malloc(max_word_buf);

    char *out_p = out_buf;
    const char *wp = words_buf;
    const char *wend = words_buf + words_len;

    while (wp < wend) {
        /* Find end of this word (next \x02 or end) */
        const char *word_start = wp;
        while (wp < wend && *wp != '\x02') wp++;
        int64_t word_len = wp - word_start;
        if (wp < wend) wp++; /* skip \x02 */

        if (word_len <= 0) continue;
        if (word_len >= max_word_buf) {
            /* Word too long, just copy as-is */
            memcpy(out_p, word_start, word_len);
            out_p += word_len;
            *out_p++ = '\x02';
            continue;
        }

        /* Copy word into work buffer */
        memcpy(buf_a, word_start, word_len);
        int64_t cur_len = word_len;
        char *cur = buf_a;
        char *tmp = buf_b;

        /* Apply all merges */
        const char *mp = merges_buf;
        for (int64_t m = 0; m < n_merges; m++) {
            const char *left = mp;
            int64_t ll = (int64_t)strlen(left);
            mp += ll + 1;
            const char *right = mp;
            int64_t rl = (int64_t)strlen(right);
            mp += rl + 1;

            int64_t merged_len = ll + rl;

            /* Quick check: need at least 2 tokens */
            int has_pair = 0;
            {
                const char *s = cur;
                const char *e = cur + cur_len;
                while (s < e) {
                    if (*s == '\0' && s + 1 < e) { has_pair = 1; break; }
                    s++;
                }
            }
            if (!has_pair) break; /* Single token, no more merges possible */

            /* Scan and merge */
            char *rp = cur;
            char *rend = cur + cur_len;
            char *wpp = tmp;
            int changed = 0;

            while (rp < rend) {
                int64_t tl = token_len(rp);
                const char *np = rp + tl + 1;

                if (tl == ll && memcmp(rp, left, ll) == 0 && np < rend) {
                    int64_t nl = token_len(np);
                    if (nl == rl && memcmp(np, right, rl) == 0) {
                        memcpy(wpp, left, ll);
                        memcpy(wpp + ll, right, rl);
                        wpp += merged_len;
                        *wpp++ = '\0';
                        rp = (char *)np + nl + 1;
                        changed = 1;
                        continue;
                    }
                }

                memcpy(wpp, rp, tl + 1);
                wpp += tl + 1;
                rp += tl + 1;
            }

            if (changed) {
                cur_len = wpp - tmp;
                char *sw = cur; cur = tmp; tmp = sw;
            }
        }

        /* Write result tokens + word separator */
        if (out_p + cur_len + 1 <= out_buf + out_buf_size) {
            memcpy(out_p, cur, cur_len);
            out_p += cur_len;
            *out_p++ = '\x02';
        }
    }

    free(buf_a);
    free(buf_b);
    return out_p - out_buf;
}


/* ================================================================
 * Test harness (compile with -DTEST_MAIN)
 * ================================================================ */
#ifdef TEST_MAIN

static void test_best_pair(void) {
    printf("=== test_best_pair ===\n");
    /* Corpus: "hello" (freq 3) and "help" (freq 2)
     * As tokens: h\0e\0l\0l\0o\0\x01h\0e\0l\0p\0 */
    char corpus[] = "h\0e\0l\0l\0o\0\x01h\0e\0l\0p";
    int64_t corpus_len = sizeof(corpus) - 1; /* exclude trailing null from sizeof */
    int64_t freqs[] = {3, 2};

    char out_l[256], out_r[256];
    int64_t count = bpe_best_pair(corpus, corpus_len, freqs, 2,
                                  out_l, out_r, 256);
    printf("  Best pair: '%s' + '%s', count=%lld\n", out_l, out_r, (long long)count);
    /* ('h','e') appears 3+2=5 times, ('l','l') appears 3 times,
       ('e','l') appears 3+2=5 times */
    /* Either (h,e) or (e,l) with count 5 */
    if (count == 5) printf("  PASS\n"); else printf("  FAIL (expected 5)\n");
}

static void test_apply_merge(void) {
    printf("=== test_apply_merge ===\n");
    /* Corpus: h\0e\0l\0l\0o\0 — merge (l, l) → ll */
    char corpus[256];
    memcpy(corpus, "h\0e\0l\0l\0o", 10);
    int64_t len = 10;

    int64_t new_len = bpe_apply_merge(corpus, len, "l", "l");
    printf("  After merge (l,l): len %lld → %lld\n", (long long)len, (long long)new_len);

    /* Should be: h\0e\0ll\0o — length 9 */
    const char *p = corpus;
    printf("  Tokens:");
    while (p < corpus + new_len) {
        printf(" '%s'", p);
        p += strlen(p) + 1;
    }
    printf("\n");

    /* Verify: h, e, ll, o */
    p = corpus;
    int ok = 1;
    if (strcmp(p, "h") != 0) ok = 0;
    p += strlen(p) + 1;
    if (strcmp(p, "e") != 0) ok = 0;
    p += strlen(p) + 1;
    if (strcmp(p, "ll") != 0) ok = 0;
    p += strlen(p) + 1;
    if (strcmp(p, "o") != 0) ok = 0;
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

static void test_apply_all_merges(void) {
    printf("=== test_apply_all_merges ===\n");
    /* Word tokens: h\0e\0l\0l\0o\0 */
    char tokens[] = "h\0e\0l\0l\0o";
    int64_t tokens_len = 10;

    /* Merges: (l, l) then (h, e) */
    char merges[] = "l\0l\0h\0e";
    int64_t merges_len = 8;

    char out[256];
    int64_t out_len = bpe_apply_all_merges(tokens, tokens_len,
                                           merges, merges_len, 2,
                                           out, 256);

    printf("  After merges (l,l) then (h,e):\n");
    const char *p = out;
    printf("  Tokens:");
    while (p < out + out_len) {
        printf(" '%s'", p);
        p += strlen(p) + 1;
    }
    printf("\n");

    /* Should be: he, ll, o */
    p = out;
    int ok = 1;
    if (strcmp(p, "he") != 0) ok = 0;
    p += strlen(p) + 1;
    if (strcmp(p, "ll") != 0) ok = 0;
    p += strlen(p) + 1;
    if (strcmp(p, "o") != 0) ok = 0;
    printf("  %s\n", ok ? "PASS" : "FAIL");
}

int main(void) {
    test_best_pair();
    test_apply_merge();
    test_apply_all_merges();
    printf("\nAll tests done.\n");
    return 0;
}

#endif /* TEST_MAIN */
