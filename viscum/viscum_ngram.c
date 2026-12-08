/* ============================================================
 * viscum_ngram.c - N-gram table of the regime labels
 * ============================================================ */

#include <string.h>

#include "viscum_ngram.h"

uint32_t viscum_hash(uint32_t h, const void *data, uint32_t n)
{
    const uint8_t *b = (const uint8_t *)data;
    for (uint32_t i = 0u; i < n; i++) {
        h = (h ^ b[i]) * VISCUM_HASH_PRIME;    /* FNV-1a */
    }
    return h;
}

/* Hash of a history, seeded with its length. */
static uint32_t hist_hash(const uint8_t *hist, uint8_t len)
{
    return viscum_hash(VISCUM_HASH_INIT ^ (uint32_t)len, hist, len);
}

/* Slot of the history or first empty slot (linear probing).
 * Cap if full and absent. */
static uint32_t ngram_probe(const viscum_ngram_table_t *table, const uint8_t *hist, uint8_t len)
{
    uint32_t idx = hist_hash(hist, len) % table->cap;

    for (uint32_t i = 0u; i < table->cap; i++) {
        const viscum_ngram_t *e = &table->entries[idx];
        if (e->hist_len == 0u) {
            return idx;
        }
        if (e->hist_len == len && memcmp(e->hist, hist, len) == 0) {
            return idx;
        }
        idx = (idx + 1u) % table->cap;
    }
    return table->cap;
}

bool viscum_ngram_init(viscum_ngram_table_t *table, void *storage, uint32_t n_entries)
{
    if (table == NULL || storage == NULL || n_entries == 0u) {
        return false;
    }
    table->entries = (viscum_ngram_t *)storage;
    table->cap     = n_entries;
    table->used    = 0u;
    (void)memset(storage, 0, n_entries * sizeof(viscum_ngram_t));
    return true;
}

const viscum_ngram_t *viscum_ngram_lookup(const viscum_ngram_table_t *table, const uint8_t *hist, uint8_t len)
{
    uint32_t idx = ngram_probe(table, hist, len);
    if (idx == table->cap || table->entries[idx].hist_len == 0u) {
        return NULL;
    }
    return &table->entries[idx];
}

uint32_t viscum_ngram_total(const viscum_ngram_t *e)
{
    uint32_t total = 0u;
    for (uint32_t c = 0u; c < VISCUM_MAX_REGIMES; c++) {
        total += e->obs_cnts[c];
    }
    return total;
}

viscum_ngram_t *viscum_ngram_register(viscum_ngram_table_t *table, const uint8_t *hist, uint8_t len)
{
    uint32_t idx = ngram_probe(table, hist, len);
    if (idx == table->cap) {
        return NULL;
    }
    viscum_ngram_t *e = &table->entries[idx];
    if (e->hist_len == 0u) {
        (void)memset(e, 0, sizeof(*e));
        (void)memcpy(e->hist, hist, len);
        e->hist_len = len;
        table->used++;
    }
    return e;
}

uint16_t viscum_ngram_key(const uint8_t *hist, uint8_t len)
{
    uint16_t key = 0u;
    for (uint8_t i = 0u; i < len; i++) {
        key = (uint16_t)((key << VISCUM_NGRAM_COMPACT_LABEL_BITS) | hist[i]);
    }
    return key;
}

const uint8_t *viscum_ngram_compact_lookup(const viscum_ngram_compact_t *table, const uint8_t *hist, uint8_t len)
{
    /* --- Check that the history is encodable --- */
    if (len > VISCUM_NGRAM_COMPACT_MAX_ORDER) {
        return NULL;
    }
    for (uint8_t i = 0u; i < len; i++) {
        if (hist[i] == 0u || hist[i] > VISCUM_NGRAM_COMPACT_MAX_LABEL) {
            return NULL;
        }
    }

    /* --- Search the key (binary search) --- */
    uint16_t key = viscum_ngram_key(hist, len);
    uint32_t lo = 0u, hi = table->n;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (table->keys[mid] < key) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == table->n || table->keys[lo] != key) {
        return NULL;
    }
    return &table->cnts[lo * table->n_regimes];
}

void viscum_hist_push(uint8_t *hist, uint8_t *len, uint8_t order, uint8_t label)
{
    if (*len < order) {
        hist[(*len)++] = label;
    } else {
        (void)memmove(hist, hist + 1, (size_t)(order - 1u));
        hist[order - 1u] = label;
    }
}
