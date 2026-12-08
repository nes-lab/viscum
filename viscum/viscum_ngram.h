/* ============================================================
 * viscum_ngram.h - N-gram table of the regime labels
 *
 * An n-gram = a label history (oldest first) + counts of the next label.
 * Filled offline, read on-device.
 * Two forms:
 *  - hash table: fixed size, open addressing, caller storage;
 *  - compact table (optional, built offline): sorted 16-bit keys (4 bits per label, binary search), 8-bit next-label counts.
 * ============================================================ */

#ifndef VISCUM_NGRAM_H
#define VISCUM_NGRAM_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#include "viscum_config.h"

/* ---------------- Hash table ---------------- */

/* One history and its next-label counts (index = label - 1). */
typedef struct {
    uint8_t  hist[VISCUM_NGRAM_MAX_ORDER];
    uint8_t  hist_len;                      /* 0 = empty slot */
    uint16_t obs_cnts[VISCUM_MAX_REGIMES];
} viscum_ngram_t;

typedef struct {
    viscum_ngram_t *entries;
    uint32_t        cap;
    uint32_t        used;
} viscum_ngram_table_t;

/* ---------------- Compact table ---------------- */

/* keys[n] increasing; cnts[k * n_regimes ...] = counts of keys[k].
 * keys == NULL: no compact table. */
typedef struct {
    const uint16_t *keys;
    const uint8_t  *cnts;
    uint32_t        n;
    uint32_t        n_regimes;
} viscum_ngram_compact_t;

/* ---------------- API ---------------- */

/* Continue the FNV-1a hash h over the n bytes of data and return the result.
 * To hash from scratch, pass h = VISCUM_HASH_INIT. */
uint32_t viscum_hash(uint32_t h, const void *data, uint32_t n);

/* Set up an empty hash table in storage, which must hold n_entries viscum_ngram_t.
 * Returns false if an argument is invalid. */
bool viscum_ngram_init(viscum_ngram_table_t *table, void *storage, uint32_t n_entries);

/* Find the entry of the history hist[len].
 * Returns NULL if the table does not contain it. */
const viscum_ngram_t *viscum_ngram_lookup(const viscum_ngram_table_t *table, const uint8_t *hist, uint8_t len);

/* Number of times the history of entry e was observed, i.e. the sum of its next-label counts. */
uint32_t viscum_ngram_total(const viscum_ngram_t *e);

/* True if e is an actual entry (not NULL, not an empty slot) observed at least min_obs times. */
static inline bool viscum_ngram_usable(const viscum_ngram_t *e, uint32_t min_obs)
{
    return e != NULL && e->hist_len > 0u && viscum_ngram_total(e) >= min_obs;
}

/* Find the entry of the history hist[len], adding it with zero counts if it is not in the table yet.
 * Returns NULL if it must be added but the table is full. */
viscum_ngram_t *viscum_ngram_register(viscum_ngram_table_t *table, const uint8_t *hist, uint8_t len);

/* Encode the history hist[len] as a 16-bit key of the compact table, 4 bits per label, the oldest label in the highest bits.
 * Labels start at 1, so the key also encodes the history length.
 * The caller must ensure that every label is <= VISCUM_NGRAM_COMPACT_MAX_LABEL and that len <= VISCUM_NGRAM_COMPACT_MAX_ORDER. */
uint16_t viscum_ngram_key(const uint8_t *hist, uint8_t len);

/* Find the history hist[len] in the compact table and return its n_regimes next-label counts.
 * Returns NULL if the history is not in the table or cannot be encoded as a key. */
const uint8_t *viscum_ngram_compact_lookup(const viscum_ngram_compact_t *table, const uint8_t *hist, uint8_t len);

/* Append label to the history hist[*len] (oldest first) and update *len.
 * Once the history holds order labels, the oldest one is dropped. */
void viscum_hist_push(uint8_t *hist, uint8_t *len, uint8_t order, uint8_t label);

#endif /* VISCUM_NGRAM_H */
