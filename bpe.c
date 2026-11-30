
#include "bpe.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>

#define BASE_VOCAB 256
#define SEPARATOR "<|endoftext|>"

typedef struct {
    uint64_t key;
    uint64_t count;
} PairEntry;

typedef struct {
    PairEntry *entries;
    size_t capacity;
    size_t used;
} PairTable;


/* ---------------- HASH TABLE ---------------- */

static uint64_t hash_key(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

static int table_init(PairTable *t) {
    t->capacity = 65536;
    t->used = 0;
    t->entries = calloc(t->capacity, sizeof(PairEntry));

    return t->entries != NULL;
}

static int table_resize(PairTable *t) {
    size_t old_capacity = t->capacity;
    PairEntry *old = t->entries;

    if (old_capacity > SIZE_MAX / 2 / sizeof(PairEntry))
        return 0;

    t->capacity *= 2;
    t->entries = calloc(t->capacity, sizeof(PairEntry));

    if (!t->entries) {
        t->entries = old;
        t->capacity = old_capacity;
        return 0;
    }

    t->used = 0;

    for (size_t i = 0; i < old_capacity; i++) {
        if (old[i].count == 0)
            continue;

        uint64_t key = old[i].key;
        size_t index = hash_key(key) & (t->capacity - 1);

        while (t->entries[index].count != 0)
            index = (index + 1) & (t->capacity - 1);

        t->entries[index] = old[i];
        t->used++;
    }

    free(old);
    return 1;
}

static int table_add(PairTable *t, uint64_t key) {
    if ((t->used + 1) * 10 >= t->capacity * 7) {
        if (!table_resize(t))
            return 0;
    }

    size_t index = hash_key(key) & (t->capacity - 1);

    while (t->entries[index].count != 0) {
        if (t->entries[index].key == key) {
            t->entries[index].count++;
            return 1;
        }

        index = (index + 1) & (t->capacity - 1);
    }

    t->entries[index].key = key;
    t->entries[index].count = 1;
    t->used++;

    return 1;
}

static void table_clear(PairTable *t) {
    memset(t->entries, 0, t->capacity * sizeof(PairEntry));
    t->used = 0;
}

static void table_free(PairTable *t) {
    free(t->entries);
    t->entries = NULL;
}


/* ---------------- PAIR COUNTING ---------------- */

static int count_pairs(
    PairTable *table,
    const uint32_t *tokens,
    const size_t *starts,
    const size_t *lengths,
    size_t doc_count
) {
    table_clear(table);

    for (size_t d = 0; d < doc_count; d++) {
        size_t start = starts[d];
        size_t len = lengths[d];

        for (size_t j = 0; j + 1 < len; j++) {
            uint32_t left = tokens[start + j];
            uint32_t right = tokens[start + j + 1];

            uint64_t key =
                ((uint64_t)left << 32) | (uint64_t)right;

            if (!table_add(table, key))
                return 0;
        }
    }

    return 1;
}

static int find_best_pair(
    const PairTable *table,
    uint64_t *best_key,
    uint64_t *best_count
) {
    *best_count = 0;
    *best_key = 0;

    for (size_t i = 0; i < table->capacity; i++) {
        PairEntry e = table->entries[i];

        if (e.count > *best_count ||
            (e.count == *best_count &&
             e.count > 0 && e.key < *best_key)) {

            *best_count = e.count;
            *best_key = e.key;
        }
    }

    return *best_count > 0;
}


/* ---------------- MERGE APPLICATION ---------------- */

static size_t apply_merge(
    const uint32_t *input,
    uint32_t *output,
    size_t *starts,
    size_t *lengths,
    size_t doc_count,
    uint32_t left,
    uint32_t right,
    uint32_t new_id
) {
    size_t output_pos = 0;

    for (size_t d = 0; d < doc_count; d++) {
        size_t old_start = starts[d];
        size_t old_len = lengths[d];

        starts[d] = output_pos;

        size_t j = 0;

        while (j < old_len) {
            uint32_t current = input[old_start + j];

            if (j + 1 < old_len &&
                current == left &&
                input[old_start + j + 1] == right) {

                output[output_pos++] = new_id;
                j += 2;
            } else {
                output[output_pos++] = current;
                j++;
            }
        }

        lengths[d] = output_pos - starts[d];
    }

    return output_pos;
}


/* ---------------- CORPUS LOADING ---------------- */

static int load_corpus(
    const char *filename,
    uint32_t **tokens_out,
    size_t **starts_out,
    size_t **lengths_out,
    size_t *doc_count_out,
    size_t *total_tokens_out
) {
    FILE *f = fopen(filename, "rb");

    if (!f) {
        perror("fopen");
        return 0;
    }

    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }

    long file_size = ftell(f);

    if (file_size < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }

    size_t n = (size_t)file_size;

    unsigned char *raw = malloc(n ? n : 1);

    if (!raw) {
        fclose(f);
        return 0;
    }

    if (fread(raw, 1, n, f) != n) {
        free(raw);
        fclose(f);
        return 0;
    }

    fclose(f);

    const unsigned char *sep =
        (const unsigned char *)SEPARATOR;

    const size_t sl = strlen(SEPARATOR);

    size_t separator_count = 0;

    for (size_t i = 0; i + sl <= n; i++) {
        if (memcmp(raw + i, sep, sl) == 0) {
            separator_count++;
            i += sl - 1;
        }
    }

    uint32_t *tokens = malloc((n ? n : 1) * sizeof(uint32_t));
    size_t *starts = malloc((separator_count + 1) * sizeof(size_t));
    size_t *lengths = malloc((separator_count + 1) * sizeof(size_t));

    if (!tokens || !starts || !lengths) {
        free(raw);
        free(tokens);
        free(starts);
        free(lengths);
        return 0;
    }

    size_t doc_count = 0;
    size_t total = 0;
    size_t segment_start = 0;

    for (size_t i = 0; i + sl <= n; i++) {
        if (memcmp(raw + i, sep, sl) == 0) {
            size_t segment_len = i - segment_start;

            if (segment_len > 0) {
                starts[doc_count] = total;
                lengths[doc_count] = segment_len;

                for (size_t j = 0; j < segment_len; j++)
                    tokens[total++] = raw[segment_start + j];

                doc_count++;
            }

            i += sl - 1;
            segment_start = i + 1;
        }
    }

    /* Include content after the final separator. */
    if (segment_start < n) {
        size_t segment_len = n - segment_start;

        starts[doc_count] = total;
        lengths[doc_count] = segment_len;

        for (size_t j = 0; j < segment_len; j++)
            tokens[total++] = raw[segment_start + j];

        doc_count++;
    }

    free(raw);

    *tokens_out = tokens;
    *starts_out = starts;
    *lengths_out = lengths;
    *doc_count_out = doc_count;
    *total_tokens_out = total;

    return 1;
}


/* ---------------- BPE TRAINING ---------------- */

int bpe_train_file(
    BPETokenizer *bpe,
    const char *filename,
    uint32_t target_vocab_size
) {
    if (!bpe || target_vocab_size < BASE_VOCAB)
        return 0;

    memset(bpe, 0, sizeof(*bpe));

    uint32_t *tokens = NULL;
    uint32_t *temporary = NULL;

    size_t *starts = NULL;
    size_t *lengths = NULL;

    size_t doc_count = 0;
    size_t total_tokens = 0;

    printf("Loading corpus...\n");

    if (!load_corpus(
        filename,
        &tokens,
        &starts,
        &lengths,
        &doc_count,
        &total_tokens
    )) {
        fprintf(stderr, "Corpus loading failed.\n");
        return 0;
    }

    printf("Documents: %zu\n", doc_count);
    printf("Initial bytes/tokens: %zu\n", total_tokens);

    if (total_tokens > SIZE_MAX / sizeof(uint32_t)) {
        free(tokens);
        free(starts);
        free(lengths);
        return 0;
    }

    temporary = malloc((total_tokens ? total_tokens : 1) *
                       sizeof(uint32_t));

    bpe->merges = calloc(
        target_vocab_size - BASE_VOCAB,
        sizeof(BPEMerge)
    );

    bpe->token_len = calloc(
        target_vocab_size,
        sizeof(uint64_t)
    );

    if (!temporary || !bpe->merges || !bpe->token_len) {
        free(tokens);
        free(temporary);
        free(starts);
        free(lengths);
        bpe_free(bpe);
        return 0;
    }

    bpe->vocab_size = BASE_VOCAB;
    bpe->merge_count = 0;

    for (uint32_t i = 0; i < BASE_VOCAB; i++)
        bpe->token_len[i] = 1;

    PairTable table;

    if (!table_init(&table)) {
        free(tokens);
        free(temporary);
        free(starts);
        free(lengths);
        bpe_free(bpe);
        return 0;
    }

    while (bpe->vocab_size < target_vocab_size) {
        if (!count_pairs(
            &table,
            tokens,
            starts,
            lengths,
            doc_count
        )) {
            fprintf(stderr, "Pair counting failed.\n");
            break;
        }

        uint64_t best_key;
        uint64_t best_count;

        if (!find_best_pair(&table, &best_key, &best_count))
            break;

        /* A pair occurring only once is not useful to merge. */
        if (best_count < 2)
            break;

        uint32_t left = (uint32_t)(best_key >> 32);
        uint32_t right = (uint32_t)best_key;

        uint32_t new_id = bpe->vocab_size;

        bpe->merges[bpe->merge_count].left = left;
        bpe->merges[bpe->merge_count].right = right;
        bpe->merges[bpe->merge_count].new_id = new_id;

        bpe->token_len[new_id] =
            bpe->token_len[left] + bpe->token_len[right];

        size_t new_total = apply_merge(
            tokens,
            temporary,
            starts,
            lengths,
            doc_count,
            left,
            right,
            new_id
        );

        uint32_t *swap = tokens;
        tokens = temporary;
        temporary = swap;

        total_tokens = new_total;

        bpe->merge_count++;
        bpe->vocab_size++;

        if (bpe->vocab_size % 100 == 0 ||
            bpe->vocab_size == target_vocab_size) {

            printf(
                "Vocabulary: %u | Pair frequency: %llu | Tokens remaining: %zu\n",
                bpe->vocab_size,
                (unsigned long long)best_count,
                total_tokens
            );
        }
    }

    table_free(&table);

    free(tokens);
    free(temporary);
    free(starts);
    free(lengths);

    printf("\nBPE training complete.\n");
    printf("Final vocabulary: %u\n", bpe->vocab_size);
    printf("Merges learned: %zu\n", bpe->merge_count);

    return 1;
}


/* ---------------- ENCODING ---------------- */

int bpe_encode(
    const BPETokenizer *bpe,
    const unsigned char *input,
    size_t input_len,
    uint32_t **tokens_out,
    size_t *token_count
) {
    if (!bpe || !tokens_out || !token_count)
        return 0;

    uint32_t *tokens = malloc(
        (input_len ? input_len : 1) * sizeof(uint32_t)
    );

    if (!tokens)
        return 0;

    for (size_t i = 0; i < input_len; i++)
        tokens[i] = input[i];

    size_t len = input_len;

    /*
       Replay merges in the exact order learned during training.
       Each merge replaces all non-overlapping occurrences.
    */
    for (size_t m = 0; m < bpe->merge_count; m++) {
        uint32_t left = bpe->merges[m].left;
        uint32_t right = bpe->merges[m].right;
        uint32_t new_id = bpe->merges[m].new_id;

        size_t read = 0;
        size_t write = 0;

        while (read < len) {
            if (read + 1 < len &&
                tokens[read] == left &&
                tokens[read + 1] == right) {

                tokens[write++] = new_id;
                read += 2;
            } else {
                tokens[write++] = tokens[read++];
            }
        }

        len = write;
    }

    *tokens_out = tokens;
    *token_count = len;

    return 1;
}


/* ---------------- DECODING ---------------- */

int bpe_decode(
    const BPETokenizer *bpe,
    const uint32_t *tokens,
    size_t token_count,
    unsigned char **output,
    size_t *output_len
) {
    if (!bpe || !output || !output_len)
        return 0;

    uint64_t total = 0;

    for (size_t i = 0; i < token_count; i++) {
        if (tokens[i] >= bpe->vocab_size)
            return 0;

        uint64_t len = bpe->token_len[tokens[i]];

        if (UINT64_MAX - total < len)
            return 0;

        total += len;
    }

    if (total > SIZE_MAX)
        return 0;

    unsigned char *result = malloc(total ? (size_t)total : 1);

    uint32_t *stack = malloc(
        (bpe->merge_count + 2) * sizeof(uint32_t)
    );

    if (!result || !stack) {
        free(result);
        free(stack);
        return 0;
    }

    size_t out_pos = 0;

    for (size_t t = 0; t < token_count; t++) {
        size_t top = 0;
        stack[top++] = tokens[t];

        while (top > 0) {
            uint32_t id = stack[--top];

            if (id < BASE_VOCAB) {
                result[out_pos++] = (unsigned char)id;
            } else {
                size_t merge_index = id - BASE_VOCAB;

                if (merge_index >= bpe->merge_count) {
                    free(result);
                    free(stack);
                    return 0;
                }

                BPEMerge merge = bpe->merges[merge_index];

                if (top + 2 > bpe->merge_count + 2) {
                    free(result);
                    free(stack);
                    return 0;
                }

                stack[top++] = merge.right;
                stack[top++] = merge.left;
            }
        }
    }

    free(stack);

    *output = result;
    *output_len = out_pos;

    return 1;
}


/* ---------------- SAVE VOCABULARY ---------------- */

int bpe_save(const BPETokenizer *bpe, const char *filename) {
    if (!bpe)
        return 0;

    FILE *f = fopen(filename, "wb");

    if (!f)
        return 0;

    const char magic[8] = {'B','P','E','T','O','K','1','\0'};

    uint32_t version = 1;
    uint32_t merge_count = (uint32_t)bpe->merge_count;

    int ok =
        fwrite(magic, 1, 8, f) == 8 &&
        fwrite(&version, sizeof(version), 1, f) == 1 &&
        fwrite(&bpe->vocab_size, sizeof(uint32_t), 1, f) == 1 &&
        fwrite(&merge_count, sizeof(merge_count), 1, f) == 1 &&
        fwrite(
            bpe->merges,
            sizeof(BPEMerge),
            bpe->merge_count,
            f
        ) == bpe->merge_count;

    fclose(f);
    return ok;
}


/* ---------------- LOAD VOCABULARY ---------------- */

int bpe_load(BPETokenizer *bpe, const char *filename) {
    if (!bpe)
        return 0;

    memset(bpe, 0, sizeof(*bpe));

    FILE *f = fopen(filename, "rb");

    if (!f)
        return 0;

    char magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t merge_count;

    if (fread(magic, 1, 8, f) != 8 ||
        memcmp(magic, "BPETOK1", 7) != 0 ||
        fread(&version, sizeof(version), 1, f) != 1 ||
        fread(&vocab_size, sizeof(vocab_size), 1, f) != 1 ||
        fread(&merge_count, sizeof(merge_count), 1, f) != 1) {
        fclose(f);
        return 0;
    }

    if (version != 1 ||
        vocab_size < BASE_VOCAB ||
        merge_count != vocab_size - BASE_VOCAB) {
        fclose(f);
        return 0;
    }

    bpe->merges = calloc(
        merge_count ? merge_count : 1,
        sizeof(BPEMerge)
    );

    bpe->token_len = calloc(vocab_size, sizeof(uint64_t));

    if (!bpe->merges || !bpe->token_len) {
        fclose(f);
        bpe_free(bpe);
        return 0;
    }

    if (fread(
        bpe->merges,
        sizeof(BPEMerge),
        merge_count,
        f
    ) != merge_count) {
        fclose(f);
        bpe_free(bpe);
        return 0;
    }

    fclose(f);

    for (uint32_t i = 0; i < BASE_VOCAB; i++)
        bpe->token_len[i] = 1;

    for (uint32_t i = 0; i < merge_count; i++) {
        BPEMerge m = bpe->merges[i];

        if (m.new_id != BASE_VOCAB + i ||
            m.left >= m.new_id ||
            m.right >= m.new_id) {
            bpe_free(bpe);
            return 0;
        }

        bpe->token_len[m.new_id] =
            bpe->token_len[m.left] +
            bpe->token_len[m.right];
    }

    bpe->vocab_size = vocab_size;
    bpe->merge_count = merge_count;

    return 1;
}


/* ---------------- CLEANUP ---------------- */

void bpe_free(BPETokenizer *bpe) {
    if (!bpe)
        return;

    free(bpe->merges);
    free(bpe->token_len);

    memset(bpe, 0, sizeof(*bpe));
}
