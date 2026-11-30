
#ifndef BPE_H
#define BPE_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint32_t left;
    uint32_t right;
    uint32_t new_id;
} BPEMerge;

typedef struct {
    uint32_t vocab_size;
    size_t merge_count;
    BPEMerge *merges;
    uint64_t *token_len;
} BPETokenizer;

int bpe_train_file(
    BPETokenizer *bpe,
    const char *filename,
    uint32_t target_vocab_size
);

int bpe_encode(
    const BPETokenizer *bpe,
    const unsigned char *input,
    size_t input_len,
    uint32_t **tokens_out,
    size_t *token_count
);

int bpe_decode(
    const BPETokenizer *bpe,
    const uint32_t *tokens,
    size_t token_count,
    unsigned char **output,
    size_t *output_len
);

int bpe_save(const BPETokenizer *bpe, const char *filename);
int bpe_load(BPETokenizer *bpe, const char *filename);

void bpe_free(BPETokenizer *bpe);

#endif
