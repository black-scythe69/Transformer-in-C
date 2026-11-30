
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bpe.h"

int main(void) {
    BPETokenizer bpe = {0};

    /* Train vocabulary */
    if (!bpe_train_file(
        &bpe,
        "C:/Users/USER/Desktop/c projects/corpus.txt",
        5000
    )) {
        printf("Training failed.\n");
        return 1;
    }

    /* Save learned merges */
    if (!bpe_save(&bpe, "tokenizer.bpe")) {
        printf("Saving failed.\n");
        bpe_free(&bpe);
        return 1;
    }

    printf("\nTokenizer saved.\n");

    /* Test encoding */
    const unsigned char text[] = "Hello, world! Transformers are interesting.";

    uint32_t *encoded = NULL;
    size_t encoded_count = 0;

    if (!bpe_encode(
        &bpe,
        text,
        strlen((const char *)text),
        &encoded,
        &encoded_count
    )) {
        printf("Encoding failed.\n");
        bpe_free(&bpe);
        return 1;
    }

    printf("\nEncoded tokens:\n");

    for (size_t i = 0; i < encoded_count; i++)
        printf("%u ", encoded[i]);

    printf("\nToken count: %zu\n", encoded_count);

    /* Test decoding */
    unsigned char *decoded = NULL;
    size_t decoded_len = 0;

    if (!bpe_decode(
        &bpe,
        encoded,
        encoded_count,
        &decoded,
        &decoded_len
    )) {
        printf("Decoding failed.\n");
        free(encoded);
        bpe_free(&bpe);
        return 1;
    }

    printf("\nDecoded text:\n");
    fwrite(decoded, 1, decoded_len, stdout);
    printf("\n");

    printf(
        "\nRound-trip successful: %s\n",
        decoded_len == strlen((const char *)text) &&
        memcmp(decoded, text, decoded_len) == 0
            ? "YES"
            : "NO"
    );

    free(encoded);
    free(decoded);
    bpe_free(&bpe);

    return 0;
}
