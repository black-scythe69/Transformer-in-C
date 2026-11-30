#include<stdio.h>
#include<stdlib.h>
#include<stdint.h>
#include<math.h>
#include<time.h>
#include<string.h>
#include "bpe.h"

#define VOCAB_SIZE 5000
#define PI 3.14159265358979323846
#define NUM_HEADS 4
#define NUM_DECODERS 3

#define ADAM_LR 0.001f
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.999f
#define ADAM_EPSILON 1e-8f
#define ADAM_WEIGHT_DECAY 0.01f

struct matrix {
    int rows;
    int cols;
    float *data;
};

typedef struct {
    struct matrix *m;  // First moment
    struct matrix *v;  // Second moment
} AdamState;

struct Token{
  uint32_t left;
  uint32_t right;
  uint32_t length;
};

//MATRICES DECLARATION
struct matrix *E, *E_in, *P, *P_in, *H, *logits, *W_vocab;
struct matrix *Wq[NUM_DECODERS][NUM_HEADS], *Wk[NUM_DECODERS][NUM_HEADS], *Wv[NUM_DECODERS][NUM_HEADS];
struct matrix *Q[NUM_DECODERS][NUM_HEADS], *K[NUM_DECODERS][NUM_HEADS], *V[NUM_DECODERS][NUM_HEADS];

struct matrix *S[NUM_DECODERS][NUM_HEADS];
struct matrix *Sm[NUM_DECODERS][NUM_HEADS];
struct matrix *A[NUM_DECODERS][NUM_HEADS];

struct matrix *O[NUM_DECODERS][NUM_HEADS];
struct matrix *O_cat[NUM_DECODERS];
struct matrix *Wo[NUM_DECODERS];
struct matrix *O_proj[NUM_DECODERS];

struct matrix *H_res[NUM_DECODERS];
struct matrix *H_final[NUM_DECODERS];
struct matrix *FFN_out[NUM_DECODERS];

struct matrix *Norm_res[NUM_DECODERS];
struct matrix *Norm_final[NUM_DECODERS];

struct matrix *gamma1[NUM_DECODERS];
struct matrix *beta1[NUM_DECODERS];
struct matrix *gamma2[NUM_DECODERS];
struct matrix *beta2[NUM_DECODERS];

struct matrix *W1[NUM_DECODERS];
struct matrix *W2[NUM_DECODERS];
struct matrix *B1[NUM_DECODERS];
struct matrix *B2[NUM_DECODERS];

struct matrix *Z1[NUM_DECODERS];
struct matrix *Z2[NUM_DECODERS];
struct matrix *Act[NUM_DECODERS];

struct matrix *dW_vocab;
struct matrix *dH_vocab;

// ADAM OPTIMIZER STATES

AdamState adam_E, adam_P, adam_W_vocab;

AdamState adam_Wq[NUM_DECODERS][NUM_HEADS];
AdamState adam_Wk[NUM_DECODERS][NUM_HEADS];
AdamState adam_Wv[NUM_DECODERS][NUM_HEADS];

AdamState adam_Wo[NUM_DECODERS];

AdamState adam_W1[NUM_DECODERS];
AdamState adam_W2[NUM_DECODERS];
AdamState adam_B1[NUM_DECODERS];
AdamState adam_B2[NUM_DECODERS];

AdamState adam_gamma1[NUM_DECODERS];
AdamState adam_beta1[NUM_DECODERS];
AdamState adam_gamma2[NUM_DECODERS];
AdamState adam_beta2[NUM_DECODERS];

int adam_timestep = 0;

//FUNCTIONS FOR MODEL WEIGHTS SAVING
// Writes the matrix's raw float values.
int writeMatrix(FILE *fp, struct matrix *m, size_t count){
    if(!fp || !m || !m->data) return 0;

    return fwrite(m->data, sizeof(float), count, fp) == count;
}

// Reads raw float values into an already allocated matrix.
int readMatrix(FILE *fp, struct matrix *m, size_t count){
    if(!fp || !m || !m->data) return 0;

    return fread(m->data, sizeof(float), count, fp) == count;
}


// Save all trainable model parameters.
int saveModel(const char *filename){

    FILE *fp = fopen(filename, "wb");
    if(!fp) return 0;

    const char magic[8] = {'C','T','G','P','T','0','1','\0'};
    uint32_t version = 1;

    if(fwrite(magic, 1, 8, fp) != 8 ||
       fwrite(&version, sizeof(version), 1, fp) != 1){
        fclose(fp);
        return 0;
    }

    int ok = 1;

    // Embeddings
    ok &= writeMatrix(fp, E, 5000 * 256);
    ok &= writeMatrix(fp, P, 512 * 256);

    // Vocabulary projection
    ok &= writeMatrix(fp, W_vocab, 256 * 5000);

    // Decoder parameters
    for(int i = 0; i < NUM_DECODERS; i++){

        for(int j = 0; j < NUM_HEADS; j++){
            ok &= writeMatrix(fp, Wq[i][j], 256 * 64);
            ok &= writeMatrix(fp, Wk[i][j], 256 * 64);
            ok &= writeMatrix(fp, Wv[i][j], 256 * 64);
        }

        ok &= writeMatrix(fp, Wo[i], 256 * 256);

        ok &= writeMatrix(fp, W1[i], 256 * 1024);
        ok &= writeMatrix(fp, W2[i], 1024 * 256);

        ok &= writeMatrix(fp, B1[i], 1024);
        ok &= writeMatrix(fp, B2[i], 256);

        ok &= writeMatrix(fp, gamma1[i], 256);
        ok &= writeMatrix(fp, beta1[i], 256);

        ok &= writeMatrix(fp, gamma2[i], 256);
        ok &= writeMatrix(fp, beta2[i], 256);
    }

    if(fclose(fp) != 0) ok = 0;

    return ok;
}


// Load parameters into matrices that have already been allocated.
int loadModel(const char *filename){

    FILE *fp = fopen(filename, "rb");
    if(!fp) return 0;

    char magic[8];
    const char expected_magic[8] = {'C','T','G','P','T','0','1','\0'};
    uint32_t version;

    if(fread(magic, 1, 8, fp) != 8 ||
       fread(&version, sizeof(version), 1, fp) != 1 ||
       memcmp(magic, expected_magic, 8) != 0 ||
       version != 1){

        fclose(fp);
        return 0;
    }

    int ok = 1;

    // Embeddings
    ok &= readMatrix(fp, E, 5000 * 256);
    ok &= readMatrix(fp, P, 512 * 256);

    // Vocabulary projection
    ok &= readMatrix(fp, W_vocab, 256 * 5000);

    // Decoder parameters
    for(int i = 0; i < NUM_DECODERS; i++){

        for(int j = 0; j < NUM_HEADS; j++){
            ok &= readMatrix(fp, Wq[i][j], 256 * 64);
            ok &= readMatrix(fp, Wk[i][j], 256 * 64);
            ok &= readMatrix(fp, Wv[i][j], 256 * 64);
        }

        ok &= readMatrix(fp, Wo[i], 256 * 256);

        ok &= readMatrix(fp, W1[i], 256 * 1024);
        ok &= readMatrix(fp, W2[i], 1024 * 256);

        ok &= readMatrix(fp, B1[i], 1024);
        ok &= readMatrix(fp, B2[i], 256);

        ok &= readMatrix(fp, gamma1[i], 256);
        ok &= readMatrix(fp, beta1[i], 256);

        ok &= readMatrix(fp, gamma2[i], 256);
        ok &= readMatrix(fp, beta2[i], 256);
    }

    fclose(fp);

    return ok;
}


//FUNCTION FOR TOKEN RECONSTRUCTION FROM TOKENISER VOCABULARY
void reconstructToken(uint32_t id, struct Token *vocab, unsigned char *output, size_t *position) {
    if (id < 256) {
        output[(*position)++] = (unsigned char)id;
        return;
    }

    reconstructToken(vocab[id].left, vocab, output, position);

    reconstructToken(vocab[id].right, vocab, output, position);
}

//FUNCTION FOR VOCABULARY CONSTRUCTION
void construct_vocabulary( struct Token *vocab){
    BPETokenizer tokenizer;
    if (!bpe_load(&tokenizer, "tokenizer.bpe")) {
      printf("Tokenizer loading failed\n");
      return;
    }
  //initialisation of first 256 characters length of tokeniser vocabulary
    for(uint32_t i = 0; i<256; i++){
      vocab[i].length = 1;
    }

    for(size_t i = 0; i<tokenizer.merge_count; i++){
      BPEMerge m = tokenizer.merges[i];

      vocab[m.new_id].left = m.left;
      vocab[m.new_id].right = m.right;

      vocab[m.new_id].length =
      vocab[m.left].length +
      vocab[m.right].length;
    }

    //validation of vocabulary
    //for (int i = 0; i < tokenizer.vocab_size; i++) {
    //  printf("ID: %d | Left: %u | Right: %u | Length: %u\n", i, vocab[i].left,  vocab[i].right,  vocab[i].length);
    //}

    int valid = 1;

    for (size_t i = 0; i < tokenizer.merge_count; i++) {
      BPEMerge m = tokenizer.merges[i];

      if (vocab[m.new_id].length != vocab[m.left].length + vocab[m.right].length) {
          printf("Error at token %u\n", m.new_id);
          valid = 0;
          break;
        }
    }

    if (valid)
      printf("Vocabulary construction successful!\n");

    uint32_t id = 258;

    unsigned char *output = malloc(vocab[id].length);
    size_t position = 0;

    reconstructToken(id, vocab, output, &position);

    printf("Token ID: %u\n", id);
    printf("Token bytes: ");

    fwrite(output, 1, position, stdout); 
    printf("\n");

    int reconstruction_valid = 1;

    for (uint32_t id = 0; id < tokenizer.vocab_size; id++) {

      unsigned char *buffer = malloc(vocab[id].length);
      size_t position = 0;

      reconstructToken(id, vocab, buffer, &position);

      if (position != vocab[id].length) {
          printf("Reconstruction failed at ID %u\n", id);
          reconstruction_valid = 0;
      }
      free(buffer);
    }

    if (reconstruction_valid)
        printf("All tokens reconstructed successfully!\n");

    free(output);
    bpe_free(&tokenizer);
}

//CORPUS LOADING FUNCTION

uint32_t *loadCorpus(
    const BPETokenizer *bpe,
    const char *filename,
    size_t *total_tokens
) {
    FILE *fp = fopen(filename, "rb");

    if (fp == NULL) {
        printf("Could not open corpus file.\n");
        return NULL;
    }

    // Find file size
    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    rewind(fp);

    if (file_size <= 0) {
        printf("Corpus file is empty or invalid.\n");
        fclose(fp);
        return NULL;
    }

    // Read complete corpus
    unsigned char *text = malloc((size_t)file_size);

    if (text == NULL) {
        printf("Corpus memory allocation failed.\n");
        fclose(fp);
        return NULL;
    }

    size_t bytes_read = fread(text, 1, (size_t)file_size, fp);
    fclose(fp);

    if (bytes_read != (size_t)file_size) {
        printf("Could not read complete corpus.\n");
        free(text);
        return NULL;
    }

    printf("Corpus loaded: %zu bytes\n", bytes_read);

    // Encode the entire corpus using the existing BPE vocabulary
    uint32_t *tokens = NULL;
    size_t token_count = 0;

    if (!bpe_encode(
        bpe,
        text,
        bytes_read,
        &tokens,
        &token_count
    )) {
        printf("Corpus BPE encoding failed.\n");
        free(text);
        return NULL;
    }

    free(text);

    *total_tokens = token_count;

    printf("Corpus BPE encoding successful!\n");
    printf("Total token IDs: %zu\n", token_count);

    printf("First 20 token IDs:\n");

    for (size_t i = 0; i < token_count && i < 20; i++) {
        printf("%u ", tokens[i]);
    }

    printf("\n");

    return tokens;
}

//FUNCTION FOR MATRIX CREATION

struct matrix *createMatrix(int rows, int cols){
  struct matrix *m=malloc(sizeof(struct matrix));
  if(m==NULL){
    printf("Memory Allocation Failed\n");
    exit(0);
   }
  m->rows=rows;
  m->cols=cols;
  m->data=calloc(rows*cols, sizeof(float));
  for(int i=0; i<(m->rows*m->cols); i++)
     m->data[i]=0.0;
  return m;
}

//FUNCTION FOR FREEING MATRIX MEMORY

void freeMatrix(struct matrix *m){
  if(m==NULL){
    return;
    }
  free(m->data);
  free(m);
  
}

//FUNCITON FOR RESETTING ACTIVATIONS


void resetActivations(int n){

    // Input matrices
    freeMatrix(E_in);
    freeMatrix(P_in);
    freeMatrix(H);

    E_in = createMatrix(n, 256);
    P_in = createMatrix(n, 256);
    H = createMatrix(n, 256);

    // Output logits
    freeMatrix(logits);
    logits = createMatrix(n, VOCAB_SIZE);

    // Decoder activations
    for(int i = 0; i < NUM_DECODERS; i++){

        for(int j = 0; j < NUM_HEADS; j++){

            freeMatrix(Q[i][j]);
            freeMatrix(K[i][j]);
            freeMatrix(V[i][j]);

            freeMatrix(S[i][j]);
            freeMatrix(Sm[i][j]);
            freeMatrix(A[i][j]);

            freeMatrix(O[i][j]);

            Q[i][j] = createMatrix(n, 64);
            K[i][j] = createMatrix(n, 64);
            V[i][j] = createMatrix(n, 64);

            S[i][j] = createMatrix(n, n);
            Sm[i][j] = createMatrix(n, n);
            A[i][j] = createMatrix(n, n);

            O[i][j] = createMatrix(n, 64);
        }

        freeMatrix(O_cat[i]);
        freeMatrix(O_proj[i]);
        freeMatrix(H_res[i]);
        freeMatrix(Norm_res[i]);
        freeMatrix(Norm_final[i]);
        freeMatrix(FFN_out[i]);
        freeMatrix(Z1[i]);
        freeMatrix(Z2[i]);
        freeMatrix(Act[i]);

        O_cat[i] = createMatrix(n, 256);
        O_proj[i] = createMatrix(n, 256);
        H_res[i] = createMatrix(n, 256);
        Norm_res[i] = createMatrix(n, 256);
        Norm_final[i] = createMatrix(n, 256);
        FFN_out[i] = createMatrix(n, 256);
        Z1[i] = createMatrix(n, 1024);
        Z2[i] = createMatrix(n, 256);
        Act[i] = createMatrix(n, 1024);
    }
}


//FUNCTION FOR INPUT SEQUENCE TOKEN EMBEDDINGS MATRIX INITIALISATION

void embeddings(struct matrix *m, struct matrix *n, uint32_t *token){
  for(int i = 0; i < m->rows; i++){
    for(int j =0; j< m->cols; j++){
      m->data[i * m->cols + j] = n->data[token[i] * n->cols + j];
    }
  }
}

//FUNCTION FOR POSITIONAL ENCODINGS
void positional_embeddings() {
    for (int i = 0; i < E_in->rows; i++) {
        for (int j = 0; j < E_in->cols; j++) {
            P_in->data[i * P_in->cols + j] = P->data[i * P->cols + j];
        }
    }
}

//GAUSSIAN RANDOM NUMBER GENERATOR

double gaussian_random(){
  double u1, u2;
  do{
    u1 = (double)rand() / ((double)RAND_MAX + 1.0);
  } while(u1 <= 0.0);

  u2 = (double)rand() / ((double)RAND_MAX + 1.0);

  return sqrt(-2 * log(u1)) * cos(2 * PI * u2);
}

//FUNCTION FOR GAUSSIAN INITIALISATION

void gaussian_init(struct matrix *m){
  if(m->data == NULL || m == NULL)
      return;
  for(int i=0; i< (m->rows * m->cols); i++){
    m->data[i] = gaussian_random() * 0.02f;

  }
} 

//FUNCTION FOR CASUAL MASKING

struct matrix *mask(struct matrix *A){
  struct matrix *m = createMatrix(A->rows, A->cols);

  for(int i = 0; i < A->rows; i++){
    for(int j = 0; j < A->cols; j++){
      if(j <= i){
        m->data[i * m->cols + j] = A->data[i * A->cols + j];
      }
      else{
        m->data[i * m->cols + j] = -1e9f;
      }
    }
  }
  return m;
}

//FUNCTION FOR SOFTMAX ACTIVATION

struct matrix *softmax(struct matrix *m) {

    if (m == NULL)
        return NULL;

    struct matrix *soft = createMatrix(m->rows, m->cols);

    if (soft == NULL)
        return NULL;

    for (int r = 0; r < m->rows; r++) {

        float max = m->data[r * m->cols];

        // Find maximum score in this row
        for (int c = 1; c < m->cols; c++) {
            float x = m->data[r * m->cols + c];

            if (x > max)
                max = x;
        }

        float sum = 0.0f;

        // Exponentiate after subtracting maximum
        for (int c = 0; c < m->cols; c++) {
            float x = m->data[r * m->cols + c];

            soft->data[r * soft->cols + c] = expf(x - max);

            sum += soft->data[r * soft->cols + c];
        }

        // Normalize
        for (int c = 0; c < m->cols; c++) {
            soft->data[r * soft->cols + c] /= sum;
        }
    }

    return soft;
}

//FUNCTION FOR HEAD OUTPUT CONCATENATION

struct matrix *concatHeads(struct matrix *O[NUM_HEADS]) {

    int rows = O[0]->rows;
    int cols = 0;

    for (int h = 0; h < NUM_HEADS; h++) {
        if (O[h] == NULL || O[h]->rows != rows)
            return NULL;
        cols += O[h]->cols;
    }

    struct matrix *C = createMatrix(rows, cols);

    if (C == NULL)
        return NULL;

    for (int h = 0; h < NUM_HEADS; h++) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < O[h]->cols; j++) {
                C->data[i * C->cols + h * O[h]->cols + j] =  O[h]->data[i * O[h]->cols + j];
            }
        }
    }
    return C;
}

//FUNCTION FOR NORMALISATION
struct matrix *layerNorm(struct matrix *X, struct matrix *gamma, struct matrix *beta) {
    if (X == NULL || gamma == NULL || beta == NULL)
        return NULL;

    if (gamma->rows != 1 || beta->rows != 1 ||
        gamma->cols != X->cols || beta->cols != X->cols)
        return NULL;

    struct matrix *Y = createMatrix(X->rows, X->cols);

    if (Y == NULL)
        return NULL;

    float epsilon = 1e-5f;

    for (int i = 0; i < X->rows; i++) {

        float mean = 0.0f;
        float variance = 0.0f;

        // Calculate mean
        for (int j = 0; j < X->cols; j++) {
            mean += X->data[i * X->cols + j];
        }

        mean /= X->cols;

        // Calculate variance
        for (int j = 0; j < X->cols; j++) {
            float diff = X->data[i * X->cols + j] - mean;
            variance += diff * diff;
        }

        variance /= X->cols;

        // Normalize, scale and shift
        for (int j = 0; j < X->cols; j++) {

            float normalized =
                (X->data[i * X->cols + j] - mean) /
                sqrtf(variance + epsilon);

            Y->data[i * Y->cols + j] =
                gamma->data[j] * normalized + beta->data[j];
        }
    }

    return Y;
}

//FUNCTION FOR  GELU ACTIVATION IN FFN

struct matrix *GELU(struct matrix *m) {
  struct matrix *r = createMatrix(m->rows, m->cols);
  for(int i = 0; i < m->rows; i++){
    for(int j = 0; j < m->cols; j++){

      float x = m->data[i * m->cols + j];
      r->data[i * r->cols + j] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
    }
  }
    return r;
}

// DERIVATIVE OF GELU (TANH APPROXIMATION)

struct matrix *GELU_derivative(struct matrix *X){
    if(X == NULL)
        return NULL;

    struct matrix *D = createMatrix(X->rows, X->cols);

    if(D == NULL)
        return NULL;

    const float c = 0.79788456f;
    const float a = 0.044715f;

    for(int i = 0; i < X->rows * X->cols; i++){
        float x = X->data[i];
        float x3 = x * x * x;
        float u = c * (x + a * x3);
        float t = tanhf(u);
        D->data[i] = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * c * (1.0f + 3.0f * a * x * x);
    }

    return D;
}

//FUNCTION FOR BIAS BROADCASTING ADDITION

struct matrix *addBias(struct matrix *X, struct matrix *B) {

    if (X == NULL || B == NULL ||
        B->rows != 1 || B->cols != X->cols)
        return NULL;

    struct matrix *R = createMatrix(X->rows, X->cols);

    if (R == NULL)
        return NULL;

    for (int i = 0; i < X->rows; i++) {
        for (int j = 0; j < X->cols; j++) {
            R->data[i * R->cols + j] =
                X->data[i * X->cols + j] + B->data[j];
        }
    }

    return R;
}

// BIAS GRADIENT: SUM GRADIENTS ACROSS ALL ROWS

struct matrix *biasGradient(struct matrix *dY){

    if(dY == NULL)
        return NULL;

    struct matrix *dB = createMatrix(1, dY->cols);

    if(dB == NULL)
        return NULL;

    for(int j = 0; j < dY->cols; j++){
        float sum = 0.0f;
        for(int i = 0; i < dY->rows; i++){
            sum += dY->data[i * dY->cols + j];
        }
        dB->data[j] = sum;
    }
    return dB;
}

//FUNCTION FOR CROSS-ENTROPY LOSS
float crossEntropyLoss(struct matrix *logits, uint32_t *targets){

    if(logits == NULL || targets == NULL ||
       logits->rows <= 0 || logits->cols <= 0)
        return NAN;

    float total_loss = 0.0f;

    for(int i = 0; i < logits->rows; i++){

        // Find maximum logit for numerical stability
        float max_logit = logits->data[i * logits->cols];
        for(int j = 1; j < logits->cols; j++){
            float x = logits->data[i * logits->cols + j];
            if(x > max_logit)
                max_logit = x;
        }

        // Calculate sum of exponentials
        float sum = 0.0f;
        for(int j = 0; j < logits->cols; j++){
            float x = logits->data[i * logits->cols + j];
            sum += expf(x - max_logit);
        }

        // Validate target
        if(targets[i] >= (uint32_t)logits->cols)
            return NAN;

        // Log-sum-exp - correct token logit
        float target_logit =
            logits->data[i * logits->cols + targets[i]];

        float loss =
            logf(sum) + max_logit - target_logit;

        total_loss += loss;
    }

    return total_loss / logits->rows;
}


//FUNCTION FOR CALCULATING GRADIENT OF CROSS-ENTROPY WITH RESPECT TO LOGITS
struct matrix *crossEntropyGradient(struct matrix *logits, uint32_t *targets){

    if(logits == NULL || targets == NULL ||
       logits->rows <= 0 || logits->cols <= 0)
        return NULL;

    struct matrix *dLogits =
        createMatrix(logits->rows, logits->cols);

    for(int i = 0; i < logits->rows; i++){
        if(targets[i] >= (uint32_t)logits->cols){
            freeMatrix(dLogits);
            return NULL;
        }

        // Find maximum logit
        float max_logit = logits->data[i * logits->cols];
        for(int j = 1; j < logits->cols; j++){
            float x = logits->data[i * logits->cols + j];
            if(x > max_logit)
                max_logit = x;
        }

        // Softmax denominator
        float sum = 0.0f;

        for(int j = 0; j < logits->cols; j++){
            sum += expf(logits->data[i * logits->cols + j] - max_logit);
        }

        // Calculate gradient
        for(int j = 0; j < logits->cols; j++){

            float probability = expf(logits->data[i * logits->cols + j] - max_logit) / sum;
            float target_value = (j == (int)targets[i]) ? 1.0f : 0.0f;
            dLogits->data[i * dLogits->cols + j] = (probability - target_value) / logits->rows;
        }
    }

    return dLogits;
}

// FUNCTION FOR ADAM INITIALISATION

AdamState adamInit(struct matrix *parameter)
{
    AdamState state;
    state.m = createMatrix(parameter->rows, parameter->cols);
    state.v = createMatrix(parameter->rows, parameter->cols);

    return state;
}

void initializeAdam()
{
    adam_E = adamInit(E);
    adam_P = adamInit(P);
    adam_W_vocab = adamInit(W_vocab);

    for(int i = 0; i < NUM_DECODERS; i++)
    {
        for(int j = 0; j < NUM_HEADS; j++)
        {
            adam_Wq[i][j] = adamInit(Wq[i][j]);
            adam_Wk[i][j] = adamInit(Wk[i][j]);
            adam_Wv[i][j] = adamInit(Wv[i][j]);
        }

        adam_Wo[i] = adamInit(Wo[i]);

        adam_W1[i] = adamInit(W1[i]);
        adam_W2[i] = adamInit(W2[i]);

        adam_B1[i] = adamInit(B1[i]);
        adam_B2[i] = adamInit(B2[i]);

        adam_gamma1[i] = adamInit(gamma1[i]);
        adam_beta1[i] = adamInit(beta1[i]);

        adam_gamma2[i] = adamInit(gamma2[i]);
        adam_beta2[i] = adamInit(beta2[i]);
    }

    printf("AdamW optimizer initialized successfully.\n");
}

//FUNCTION FOR UPDATING ADAMW

void adamUpdate(struct matrix *parameter, struct matrix *gradient, AdamState *state, int timestep, float learning_rate, float beta1, float beta2, float epsilon, float weight_decay, int apply_weight_decay){
    if(parameter == NULL || gradient == NULL || state == NULL || state->m == NULL || state->v == NULL)
    {
        printf("AdamW: NULL matrix encountered\n");
        exit(1);
    }

    if(parameter->rows != gradient->rows || parameter->cols != gradient->cols)
    {
        printf("AdamW: Dimension mismatch\n");
        exit(1);
    }

    float bias_correction1 = 1.0f - powf(beta1, timestep);
    float bias_correction2 = 1.0f - powf(beta2, timestep);
    int total = parameter->rows * parameter->cols;

    for(int i = 0; i < total; i++)
    {
        float g = gradient->data[i];
        // First moment
        state->m->data[i] = beta1 * state->m->data[i] + (1.0f - beta1) * g;

        // Second moment
        state->v->data[i] = beta2 * state->v->data[i] + (1.0f - beta2) * g * g;

        // Bias correction
        float m_hat = state->m->data[i] / bias_correction1;
        float v_hat = state->v->data[i] / bias_correction2;

        // Adam update
        parameter->data[i] -= learning_rate * m_hat / (sqrtf(v_hat) + epsilon);

        // Decoupled weight decay
        if(apply_weight_decay)
        {
            parameter->data[i] -= learning_rate * weight_decay * parameter->data[i];
        }
    }
}

//FUNCTION FOR DECODER BLOCK UPDATE

void updateDecoderBlock(int layer, struct matrix **dWq, struct matrix **dWk, struct matrix **dWv, struct matrix *dWo, struct matrix *dW1, struct matrix *dB1, struct matrix *dW2, struct matrix *dB2, struct matrix *dGamma1, struct matrix *dBeta1, struct matrix *dGamma2, struct matrix *dBeta2){
    for(int h = 0; h < NUM_HEADS; h++)
    {
        adamUpdate(Wq[layer][h], dWq[h], &adam_Wq[layer][h], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);
        adamUpdate(Wk[layer][h], dWk[h], &adam_Wk[layer][h], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);
        adamUpdate(Wv[layer][h], dWv[h], &adam_Wv[layer][h], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);
    }

    adamUpdate(Wo[layer], dWo, &adam_Wo[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);
    adamUpdate(W1[layer], dW1, &adam_W1[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);
    adamUpdate(W2[layer], dW2, &adam_W2[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);

    // Biases: no weight decay
    adamUpdate(B1[layer], dB1, &adam_B1[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 0.0f, 0);
    adamUpdate(B2[layer], dB2, &adam_B2[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 0.0f, 0);

    // LayerNorm parameters: no weight decay
    adamUpdate(gamma1[layer], dGamma1, &adam_gamma1[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 0.0f, 0);
    adamUpdate(beta1[layer], dBeta1, &adam_beta1[layer], adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 0.0f, 0);
    adamUpdate(gamma2[layer], dGamma2, &adam_gamma2[layer],adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 0.0f, 0);
    adamUpdate(beta2[layer], dBeta2, &adam_beta2[layer], adam_timestep, ADAM_LR, ADAM_BETA1,ADAM_BETA2, ADAM_EPSILON, 0.0f, 0);
}

//FUNCTION FOR MATRIX MULTIPLICATION

struct matrix *multiply(struct matrix *a, struct matrix *b){

    if(a == NULL || b == NULL || a->cols != b->rows)
        return NULL;

    struct matrix *R = createMatrix(a->rows, b->cols);

    for(int i = 0; i < a->rows; i++){
        for(int k = 0; k < a->cols; k++){
            float a_ik = a->data[i * a->cols + k];
            for(int j = 0; j < b->cols; j++){
                R->data[i * R->cols + j] += a_ik * b->data[k * b->cols + j];
            }
        }
      }
    return R;
}

/*
struct matrix *multiply(struct matrix *a, struct matrix *b){

    printf("MULTIPLY CALLED\n");

    if(a == NULL){
        printf("ERROR: matrix a is NULL\n");
        return NULL;
    }

    if(b == NULL){
        printf("ERROR: matrix b is NULL\n");
        return NULL;
    }

    printf("A dimensions: %d x %d\n", a->rows, a->cols);
    printf("B dimensions: %d x %d\n", b->rows, b->cols);

    if(a->cols != b->rows){
        printf("ERROR: incompatible dimensions\n");
        return NULL;
    }

    struct matrix *result = createMatrix(a->rows, b->cols);

    if(result == NULL){
        printf("ERROR: result matrix allocation failed\n");
        return NULL;
    }

    for(int i = 0; i < a->rows; i++){
        for(int j = 0; j < b->cols; j++){
            for(int k = 0; k < a->cols; k++){
                result->data[i * result->cols + j] +=
                    a->data[i * a->cols + k] *
                    b->data[k * b->cols + j];
            }
        }
    }

    return result;
}*/


//FUNCTION FOR SCALAR WITH MATRIX MULTIPLICATION

struct matrix *scalar(struct matrix *A, float n){
  struct matrix *s=createMatrix(A->rows, A->cols);
  int i, j;
  for(i=0; i<A->rows; i++){
    for(j=0; j<A->cols; j++){
        s->data[i*A->cols+j]= n*A->data[i*A->cols+j];
      }
   }
  return s;
}

//FUNCTION FOR MATRIX ADDITION

struct matrix *add(struct matrix *a, struct matrix *b){
  struct matrix *R= createMatrix(a->rows, b->cols);
  int i;
  for(i=0; i<(a->rows*a->cols); i++)
     R->data[i]=a->data[i] + b->data[i];
 return R;
}

//FUNCTION FOR MATRIX SUBTRACTION

struct matrix *subtract(struct matrix *a, struct matrix *b){
  struct matrix *R=createMatrix(a->rows, a->cols);
  int i;
  for(i=0; i<(a->rows*a->cols); i++)
     R->data[i]=a->data[i] - b->data[i];
  return R;
}

//FUNCTION FOR MATRIX TRANSPOSING

struct matrix *transpose(struct matrix *A){
  struct matrix *T = createMatrix(A->cols, A->rows);
  int i, j;
  for(i=0; i<A->rows; i++){
    for(j=0; j<A->cols; j++){
       T->data[j*A->rows+i]=A->data[i*A->cols+j];
      }
   }
   return T;
}

//FUNCTION FOR MATRIX ASSIGNMENT

int assign(struct matrix *A, struct matrix *B){
  int i;
  for(i=0; i<(A->rows*A->cols); i++){
    A->data[i]=B->data[i];
   }
   return 1;
}

//FUNCTION FOR FORWARD PASS

void forward(uint32_t *token, uint32_t token_count){

  // getting token embeddings of the input sequence
  embeddings(E_in, E, token);
  //for (int j = 0; j < 10; j++) {
  //  printf("%f ", E_in->data[j]);
  //}
  //printf("\n");

  // getting positional encodings of the input sequence
  positional_embeddings();
  //for (int j = 0; j < 10; j++) {
  //  printf("%f ", P_in->data[j]);
  //}

  //getting the total input sequence representation
  struct matrix *temp = add(E_in, P_in);
  assign(H, temp);
  freeMatrix(temp);

  //generating query, key and value
  //layer 0
  for(int head=0; head<4; head++){

    struct matrix *temp1 = multiply(H, Wq[0][head]);
    assign(Q[0][head], temp1);
    freeMatrix(temp1);

    struct matrix *temp2 = multiply(H, Wk[0][head]);   //calculating key
    assign(K[0][head], temp2);
    freeMatrix(temp2);

    struct matrix *temp3 = multiply(H, Wv[0][head]);   //calculating value
    assign(V[0][head], temp3);
    freeMatrix(temp3);

    struct matrix *KT = transpose(K[0][head]);         //calculating attention scores
    struct matrix *N = multiply(Q[0][head], KT);
    struct matrix * temp4 = scalar(N, 0.125);
    assign(S[0][head], temp4);
    freeMatrix(KT);
    freeMatrix(N);
    freeMatrix(temp4);

    struct matrix *temp5 = mask(S[0][head]);
    assign(Sm[0][head], temp5);
    freeMatrix(temp5);

    struct matrix *temp6 = softmax(Sm[0][head]);
    assign(A[0][head], temp6);
    freeMatrix(temp6);

    struct matrix *temp7 = multiply(A[0][head], V[0][head]);
    assign(O[0][head], temp7);
    freeMatrix(temp7);
  }

  struct matrix *temp8 = concatHeads(O[0]);
  assign(O_cat[0], temp8);
  freeMatrix(temp8);

  struct matrix *temp9 = multiply(O_cat[0], Wo[0]);
  assign(O_proj[0], temp9);
  freeMatrix(temp9);

  struct matrix *temp10 = add(O_proj[0], H);
  assign(H_res[0], temp10);
  freeMatrix(temp10);  

  struct matrix *temp11 = layerNorm(H_res[0], gamma1[0], beta1[0]);  //Layer norm b4 FFN
  assign(Norm_res[0], temp11);
  freeMatrix(temp11);

  struct matrix *temph1 = multiply(Norm_res[0], W1[0]);
  struct matrix *temph11 = addBias(temph1, B1[0]);
  assign(Z1[0], temph11);
  struct matrix *active = GELU(Z1[0]);
  assign(Act[0], active);
  struct matrix *temph2 = multiply(Act[0], W2[0]);
  struct matrix *temph21 = addBias(temph2, B2[0]);
  assign(FFN_out[0], temph21);
  freeMatrix(temph1);
  freeMatrix(temph11);
  freeMatrix(temph2);
  freeMatrix(temph21);
  freeMatrix(active);

  struct matrix *tempout = add(FFN_out[0], Norm_res[0]);
  assign(Z2[0], tempout);
  struct matrix *temp12 = layerNorm(Z2[0], gamma2[0], beta2[0]);
  assign(Norm_final[0], temp12); // output of decoder block 1
  freeMatrix(tempout);
  freeMatrix(temp12);
  //DECODER BLOCK 1 ENDS


  // =============================================
  // DECODER LAYER 2
  // Input: Norm_final[0]
  // =============================================

  for(int head = 0; head < NUM_HEADS; head++){

    // Query, Key, Value
    struct matrix *temp21 = multiply(Norm_final[0], Wq[1][head]);
    assign(Q[1][head], temp21);
    freeMatrix(temp21);

    struct matrix *temp22 = multiply(Norm_final[0], Wk[1][head]);
    assign(K[1][head], temp22);
    freeMatrix(temp22);

    struct matrix *temp23 = multiply(Norm_final[0], Wv[1][head]);
    assign(V[1][head], temp23);
    freeMatrix(temp23);

    // Attention scores
    struct matrix *KT = transpose(K[1][head]);
    struct matrix *N = multiply(Q[1][head], KT);
    struct matrix *temp24 = scalar(N, 0.125f);

    assign(S[1][head], temp24);

    freeMatrix(KT);
    freeMatrix(N);
    freeMatrix(temp24);

    // Causal mask
    struct matrix *temp25 = mask(S[1][head]);
    assign(Sm[1][head], temp25);
    freeMatrix(temp25);

    // Softmax
    struct matrix *temp26 = softmax(Sm[1][head]);
    assign(A[1][head], temp26);
    freeMatrix(temp26);

    // Attention output
    struct matrix *temp27 = multiply(A[1][head], V[1][head]);
    assign(O[1][head], temp27);
    freeMatrix(temp27);
  }

  // Concatenate heads
  struct matrix *temp28 = concatHeads(O[1]);
  assign(O_cat[1], temp28);
  freeMatrix(temp28);
  // Output projection
  struct matrix *temp29 = multiply(O_cat[1], Wo[1]);
  assign(O_proj[1], temp29);
  freeMatrix(temp29);

  // First residual + LayerNorm
  struct matrix *temp210 = add(O_proj[1], Norm_final[0]);
  assign(H_res[1], temp210);
  freeMatrix(temp210);

  struct matrix *temp211 = layerNorm(H_res[1], gamma1[1], beta1[1]);
  assign(Norm_res[1], temp211);
  freeMatrix(temp211);

  // FFN: First linear transformation
  struct matrix *temp2h1 = multiply(Norm_res[1], W1[1]);
  struct matrix *temp2h11 = addBias(temp2h1, B1[1]);

  assign(Z1[1], temp2h11);

  freeMatrix(temp2h1);
  freeMatrix(temp2h11);

  // GELU
  struct matrix *active2 = GELU(Z1[1]);
  assign(Act[1], active2);
  freeMatrix(active2);

  // FFN: Second linear transformation
  struct matrix *temp2h2 = multiply(Act[1], W2[1]);
  struct matrix *temp2h21 = addBias(temp2h2, B2[1]);

  assign(FFN_out[1], temp2h21);

  freeMatrix(temp2h2);
  freeMatrix(temp2h21);

  // Second residual + LayerNorm
  struct matrix *tempout2 = add(FFN_out[1], Norm_res[1]);
  assign(Z2[1], tempout2);
  struct matrix *temp212 = layerNorm(Z2[1], gamma2[1], beta2[1]);
  assign(Norm_final[1], temp212);

  freeMatrix(tempout2);
  freeMatrix(temp212);

  // DECODER LAYER 2 ENDS

  // =============================================
  // DECODER LAYER 3
  // Input: Norm_final[1]
  // =============================================

  for(int head = 0; head < NUM_HEADS; head++){

    // Query, Key, Value
    struct matrix *temp31 = multiply(Norm_final[1], Wq[2][head]);
    assign(Q[2][head], temp31);
    freeMatrix(temp31);

    struct matrix *temp32 = multiply(Norm_final[1], Wk[2][head]);
    assign(K[2][head], temp32);
    freeMatrix(temp32);

    struct matrix *temp33 = multiply(Norm_final[1], Wv[2][head]);
    assign(V[2][head], temp33);
    freeMatrix(temp33);

    // Attention scores
    struct matrix *KT = transpose(K[2][head]);
    struct matrix *N = multiply(Q[2][head], KT);
    struct matrix *temp34 = scalar(N, 0.125f);

    assign(S[2][head], temp34);

    freeMatrix(KT);
    freeMatrix(N);
    freeMatrix(temp34);

    // Causal mask
    struct matrix *temp35 = mask(S[2][head]);
    assign(Sm[2][head], temp35);
    freeMatrix(temp35);

    // Softmax
    struct matrix *temp36 = softmax(Sm[2][head]);
    assign(A[2][head], temp36);
    freeMatrix(temp36);

    // Attention output
    struct matrix *temp37 = multiply(A[2][head], V[2][head]);
    assign(O[2][head], temp37);
    freeMatrix(temp37);
  }

  // Concatenate heads
  struct matrix *temp38 = concatHeads(O[2]);
  assign(O_cat[2], temp38);
  freeMatrix(temp38);

  // Output projection
  struct matrix *temp39 = multiply(O_cat[2], Wo[2]);
  assign(O_proj[2], temp39);
  freeMatrix(temp39);

  // First residual + LayerNorm
  struct matrix *temp310 = add(O_proj[2], Norm_final[1]);
  assign(H_res[2], temp310);
  freeMatrix(temp310);

  struct matrix *temp311 = layerNorm(H_res[2], gamma1[2], beta1[2]);
  assign(Norm_res[2], temp311);
  freeMatrix(temp311);

  // FFN: First linear transformation
  struct matrix *temp3h1 = multiply(Norm_res[2], W1[2]);
  struct matrix *temp3h11 = addBias(temp3h1, B1[2]);

  assign(Z1[2], temp3h11);

  freeMatrix(temp3h1);
  freeMatrix(temp3h11);

  // GELU
  struct matrix *active3 = GELU(Z1[2]);
  assign(Act[2], active3);
  freeMatrix(active3);

  // FFN: Second linear transformation
  struct matrix *temp3h2 = multiply(Act[2], W2[2]);
  struct matrix *temp3h21 = addBias(temp3h2, B2[2]);

  assign(FFN_out[2], temp3h21);

  freeMatrix(temp3h2);
  freeMatrix(temp3h21);

  // Second residual + LayerNorm
  struct matrix *tempout3 = add(FFN_out[2], Norm_res[2]);
  assign(Z2[2], tempout3);
  struct matrix *temp312 = layerNorm(Z2[2], gamma2[2], beta2[2]);
  assign(Norm_final[2], temp312);

  freeMatrix(tempout3);
  freeMatrix(temp312);

  // DECODER LAYER 3 ENDS  

}

// Calculate loss without performing backpropagation.

float calculateSequenceLoss(uint32_t *input, uint32_t *targets, int input_count){
    resetActivations(input_count);
    forward(input, (uint32_t)input_count);
    struct matrix *temp = multiply(Norm_final[2], W_vocab);

    if(temp == NULL){
        return NAN;
    }

    float loss = crossEntropyLoss(temp, targets);
    freeMatrix(temp);
    return loss;
}

//GRADIENT CHECKER FUNCTION

int checkGradient(struct matrix *parameter, struct matrix *analytical_gradient, uint32_t *input, uint32_t *targets, int input_count, const char *name){
    if(parameter == NULL || analytical_gradient == NULL){
        printf("%s: NULL matrix\n", name);
        return 0;
    }

    if(parameter->rows != analytical_gradient->rows ||
       parameter->cols != analytical_gradient->cols){
        printf("%s: Dimension mismatch\n", name);
        return 0;
    }

    // Find the element with the largest absolute analytical gradient.
    int best_index = 0;
    float max_gradient = 0.0f;

    int total = parameter->rows * parameter->cols;

    for(int i = 0; i < total; i++){

        float g = fabsf(analytical_gradient->data[i]);

        if(!isfinite(g)){
            printf("%s: Non-finite analytical gradient\n", name);
            return 0;
        }

        if(g > max_gradient){
            max_gradient = g;
            best_index = i;
        }
    }

    if(max_gradient < 1e-10f){
        printf("%s: Gradient too small to test\n", name);
        return 0;
    }

    // Save original parameter.
    float original = parameter->data[best_index];

    // Small perturbation.
    const float epsilon = 1e-2f;

    // Calculate L(theta + epsilon).
    parameter->data[best_index] = original + epsilon;

    float loss_plus = calculateSequenceLoss(input, targets, input_count);

    // Calculate L(theta - epsilon).
    parameter->data[best_index] = original - epsilon;

    float loss_minus = calculateSequenceLoss(input, targets, input_count);

    // Restore original parameter.
    parameter->data[best_index] = original;

    if(!isfinite(loss_plus) || !isfinite(loss_minus)){
        printf("%s: Numerical loss calculation failed\n", name);
        return 0;
    }

    // Central finite difference.
    float numerical_gradient = (loss_plus - loss_minus) / (2.0f * epsilon);

    float analytical = analytical_gradient->data[best_index];
    float absolute_error = fabsf(numerical_gradient - analytical);
    float relative_error = absolute_error / (fabsf(numerical_gradient) + fabsf(analytical) + 1e-8f);

    printf("\nGradient check: %s\n", name);
    printf("Index: %d\n", best_index);
    printf("Analytical gradient: % .9e\n", analytical);
    printf("Numerical gradient:  % .9e\n", numerical_gradient);
    printf("Absolute error:      % .9e\n", absolute_error);
    printf("Relative error:      % .9e\n", relative_error);

    if(relative_error < 0.05f){
        printf("RESULT: PASS\n");
        return 1;
    }
    else{
        printf("RESULT: CHECK FAILED\n");
        return 0;
    }
}

//FUNCTION FOR BACKPASS OF VOCABULARY WEIGHTS
int backwardVocabulary(struct matrix *H, struct matrix *W_vocab, struct matrix *dLogits, struct matrix *dW_vocab, struct matrix *dH_vocab){

    if(H == NULL || W_vocab == NULL || dLogits == NULL || dW_vocab == NULL || dH_vocab == NULL)
        return 0;

    // dW_vocab = H^T * dLogits

    struct matrix *H_T = transpose(H);

    struct matrix *temp1 = multiply(H_T, dLogits);

    if(temp1 == NULL){
        freeMatrix(H_T);
        return 0;
    }

    if(!assign(dW_vocab, temp1)){
        freeMatrix(H_T);
        freeMatrix(temp1);
        return 0;
    }

    // dH_vocab = dLogits * W_vocab^T

    struct matrix *W_T = transpose(W_vocab);

    struct matrix *temp2 = multiply(dLogits, W_T);

    if(temp2 == NULL){
        freeMatrix(H_T);
        freeMatrix(temp1);
        freeMatrix(W_T);
        return 0;
    }

    if(!assign(dH_vocab, temp2)){
        freeMatrix(H_T);
        freeMatrix(temp1);
        freeMatrix(W_T);
        freeMatrix(temp2);
        return 0;
    }

    freeMatrix(H_T);
    freeMatrix(temp1);
    freeMatrix(W_T);
    freeMatrix(temp2);

    return 1;
}

//FUNCTION FOR BACKPASS OF LAYER NORMALISATION
int layerNormBackward(struct matrix *X, struct matrix *gamma, struct matrix *dY, struct matrix *dX, struct matrix *dGamma, struct matrix *dBeta){
    
    if(X == NULL || gamma == NULL || dY == NULL || dX == NULL || dGamma == NULL || dBeta == NULL)
        return 0;

    int T = X->rows;
    int D = X->cols;
    float eps = 1e-5f;

    if(gamma->rows != 1 || gamma->cols != D || dY->rows != T || dY->cols != D || dX->rows != T || dX->cols != D || dGamma->rows != 1 || dGamma->cols != D || dBeta->rows != 1 || dBeta->cols != D)
        return 0;

    // Reset parameter gradients
    for(int i = 0; i < D; i++){
        dGamma->data[i] = 0.0f;
        dBeta->data[i] = 0.0f;
    }

    // Cache normalized input
    struct matrix *X_hat = createMatrix(T, D);

    if(X_hat == NULL)
        return 0;

    // Calculate mean, variance and normalized values
    for(int t = 0; t < T; t++){

        float mean = 0.0f;
        float variance = 0.0f;

        for(int i = 0; i < D; i++)
            mean += X->data[t * D + i];

        mean /= D;

        for(int i = 0; i < D; i++){
            float diff = X->data[t * D + i] - mean;
            variance += diff * diff;
        }

        variance /= D;

        float inv_std = 1.0f / sqrtf(variance + eps);

        for(int i = 0; i < D; i++){

            float xhat = (X->data[t * D + i] - mean) * inv_std;

            X_hat->data[t * D + i] = xhat;

            float dy = dY->data[t * D + i];

            // dGamma and dBeta
            dGamma->data[i] += dy * xhat;
            dBeta->data[i] += dy;
        }
    }

    // Calculate gradient with respect to X
    for(int t = 0; t < T; t++){

        float mean = 0.0f;
        float variance = 0.0f;

        for(int i = 0; i < D; i++)
            mean += X->data[t * D + i];

        mean /= D;

        for(int i = 0; i < D; i++){
            float diff = X->data[t * D + i] - mean;
            variance += diff * diff;
        }

        variance /= D;

        float inv_std = 1.0f / sqrtf(variance + eps);

        float sum_g = 0.0f;
        float sum_g_xhat = 0.0f;

        for(int i = 0; i < D; i++){

            float g = dY->data[t * D + i] * gamma->data[i];

            float xhat = X_hat->data[t * D + i];

            sum_g += g;
            sum_g_xhat += g * xhat;
        }

        for(int i = 0; i < D; i++){

            float g = dY->data[t * D + i] * gamma->data[i];

            float xhat = X_hat->data[t * D + i];

            dX->data[t * D + i] = (inv_std / D) * (D * g - sum_g - xhat * sum_g_xhat);
        }
    }
    freeMatrix(X_hat);
    return 1;
}

// BACKPROPAGATION THROUGH FFN

int ffnBackward(struct matrix *X, struct matrix *Z1, struct matrix *Act, struct matrix *W1, struct matrix *W2, struct matrix *dFFN, struct matrix *dW1, struct matrix *dB1, struct matrix *dW2, struct matrix *dB2, struct matrix *dX){

    if(X == NULL || Z1 == NULL || Act == NULL || W1 == NULL || W2 == NULL || dFFN == NULL || dW1 == NULL || dB1 == NULL || dW2 == NULL || dB2 == NULL || dX == NULL)
        return 0;

    int T = X->rows;
    int D = X->cols;
    int F = W1->cols;

    if(W1->rows != D || W2->rows != F || W2->cols != D || Z1->rows != T || Z1->cols != F || Act->rows != T || Act->cols != F || dFFN->rows != T || dFFN->cols != D)
        return 0;

    // 1. dW2 = Act^T * dFFN

    struct matrix *Act_T = transpose(Act);
    struct matrix *temp1 = multiply(Act_T, dFFN);

    if(temp1 == NULL){
        freeMatrix(Act_T);
        return 0;
    }

    if(!assign(dW2, temp1)){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        return 0;
    }

    // 2. dB2 = sum(dFFN)

    struct matrix *temp2 = biasGradient(dFFN);

    if(temp2 == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        return 0;
    }

    if(!assign(dB2, temp2)){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        return 0;
    }

    // 3. dAct = dFFN * W2^T

    struct matrix *W2_T = transpose(W2);
    struct matrix *dAct = multiply(dFFN, W2_T);

    if(dAct == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        return 0;
    }

    // 4. dZ1 = dAct * GELU'(Z1)

    struct matrix *gelu_deriv = GELU_derivative(Z1);

    if(gelu_deriv == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        return 0;
    }

    struct matrix *dZ1 = createMatrix(T, F);

    if(dZ1 == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        return 0;
    }

    for(int i = 0; i < T * F; i++){
        dZ1->data[i] = dAct->data[i] * gelu_deriv->data[i];
    }

    // 5. dW1 = X^T * dZ1

    struct matrix *X_T = transpose(X);
    struct matrix *temp3 = multiply(X_T, dZ1);

    if(temp3 == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        freeMatrix(dZ1);
        freeMatrix(X_T);
        return 0;
    }

    if(!assign(dW1, temp3)){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        freeMatrix(dZ1);
        freeMatrix(X_T);
        freeMatrix(temp3);
        return 0;
    }

    // 6. dB1 = sum(dZ1)

    struct matrix *temp4 = biasGradient(dZ1);

    if(temp4 == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        freeMatrix(dZ1);
        freeMatrix(X_T);
        freeMatrix(temp3);
        return 0;
    }

    if(!assign(dB1, temp4)){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        freeMatrix(dZ1);
        freeMatrix(X_T);
        freeMatrix(temp3);
        freeMatrix(temp4);
        return 0;
    }

    // 7. dX = dZ1 * W1^T

    struct matrix *W1_T = transpose(W1);
    struct matrix *temp5 = multiply(dZ1, W1_T);

    if(temp5 == NULL){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        freeMatrix(dZ1);
        freeMatrix(X_T);
        freeMatrix(temp3);
        freeMatrix(temp4);
        freeMatrix(W1_T);
        return 0;
    }

    if(!assign(dX, temp5)){
        freeMatrix(Act_T);
        freeMatrix(temp1);
        freeMatrix(temp2);
        freeMatrix(W2_T);
        freeMatrix(dAct);
        freeMatrix(gelu_deriv);
        freeMatrix(dZ1);
        freeMatrix(X_T);
        freeMatrix(temp3);
        freeMatrix(temp4);
        freeMatrix(W1_T);
        freeMatrix(temp5);
        return 0;
    }

    // FREE TEMPORARY MATRICES

    freeMatrix(Act_T);
    freeMatrix(temp1);
    freeMatrix(temp2);
    freeMatrix(W2_T);
    freeMatrix(dAct);
    freeMatrix(gelu_deriv);
    freeMatrix(dZ1);
    freeMatrix(X_T);
    freeMatrix(temp3);
    freeMatrix(temp4);
    freeMatrix(W1_T);
    freeMatrix(temp5);

    return 1;
}

//FUNCTION FOR SOFTMAX BACKPROP

struct matrix *softmaxBackward(struct matrix *A, struct matrix *dA){
    if(A == NULL || dA == NULL)
        return NULL;

    if(A->rows != dA->rows || A->cols != dA->cols)
        return NULL;

    struct matrix *dS = createMatrix(A->rows, A->cols);

    if(dS == NULL)
        return NULL;

    for(int i = 0; i < A->rows; i++){
        float sum = 0.0f;

        // Calculate sum(A[j] * dA[j])
        for(int j = 0; j < A->cols; j++){
            int idx = i * A->cols + j;
            sum += A->data[idx] * dA->data[idx];
        }

        // Calculate dS[j]
        for(int j = 0; j < A->cols; j++){
            int idx = i * A->cols + j;
            dS->data[idx] = A->data[idx] * (dA->data[idx] - sum);
        }
    }
    return dS;
}

//FUNCTION FOR ATTENTION SCORE BACKPROP

void attentionScoreBackward(struct matrix *Q, struct matrix *K, struct matrix *dS, struct matrix *dQ, struct matrix *dK){
    if(Q == NULL || K == NULL || dS == NULL || dQ == NULL || dK == NULL)
        return;

    // dQ = dS * K / sqrt(dimension)
    struct matrix *K_T = transpose(K);
    struct matrix *temp_dQ = multiply(dS, K);

    // dK = dS^T * Q / sqrt(dimension)
    struct matrix *dS_T = transpose(dS);
    struct matrix *temp_dK = multiply(dS_T, Q);

    if(K_T == NULL || temp_dQ == NULL || dS_T == NULL || temp_dK == NULL)
        return;

    float scale = 1.0f / sqrtf((float)Q->cols);

    for(int i = 0; i < temp_dQ->rows * temp_dQ->cols; i++)
        temp_dQ->data[i] *= scale;

    for(int i = 0; i < temp_dK->rows * temp_dK->cols; i++)
        temp_dK->data[i] *= scale;

    assign(dQ, temp_dQ);
    assign(dK, temp_dK);

    freeMatrix(K_T);
    freeMatrix(temp_dQ);
    freeMatrix(dS_T);
    freeMatrix(temp_dK);
}

//FUNCTION FOR QUERY, KEY, VALUE BACKPROP

void qkvBackward(struct matrix *X, struct matrix *Wq, struct matrix *Wk, struct matrix *Wv, struct matrix *dQ, struct matrix *dK, struct matrix *dV, struct matrix *dWq, struct matrix *dWk, struct matrix *dWv, struct matrix *dX){
    if(!X || !Wq || !Wk || !Wv || !dQ || !dK || !dV || !dWq || !dWk || !dWv || !dX)
        return;

    // Weight gradients
    struct matrix *X_T = transpose(X);

    struct matrix *temp1 = multiply(X_T, dQ);
    struct matrix *temp2 = multiply(X_T, dK);
    struct matrix *temp3 = multiply(X_T, dV);

    assign(dWq, temp1);
    assign(dWk, temp2);
    assign(dWv, temp3);

    // Input gradients
    struct matrix *Wq_T = transpose(Wq);
    struct matrix *Wk_T = transpose(Wk);
    struct matrix *Wv_T = transpose(Wv);

    struct matrix *dx1 = multiply(dQ, Wq_T);
    struct matrix *dx2 = multiply(dK, Wk_T);
    struct matrix *dx3 = multiply(dV, Wv_T);

    // Sum the three gradients
    for(int i = 0; i < dX->rows * dX->cols; i++){
        dX->data[i] =
            dx1->data[i] +
            dx2->data[i] +
            dx3->data[i];
    }

    freeMatrix(X_T);
    freeMatrix(temp1);
    freeMatrix(temp2);
    freeMatrix(temp3);

    freeMatrix(Wq_T);
    freeMatrix(Wk_T);
    freeMatrix(Wv_T);

    freeMatrix(dx1);
    freeMatrix(dx2);
    freeMatrix(dx3);
}

int attentionHeadsBackward(
    int layer,
    struct matrix *X,
    struct matrix *dH_res,
    struct matrix *dO_cat,
    struct matrix **dWq_out,
    struct matrix **dWk_out,
    struct matrix **dWv_out,
    struct matrix **dBlockInput
){
    if(X == NULL || dH_res == NULL || dO_cat == NULL || dWq_out == NULL || dWk_out == NULL || dWv_out == NULL || dBlockInput == NULL){
        return 0;
    }

    int T = X->rows;

    if(dH_res->rows != T || dH_res->cols != 256 || dO_cat->rows != T || dO_cat->cols != 256){
        return 0;
    }

    struct matrix *dO_head[NUM_HEADS] = {NULL};
    struct matrix *dA_head[NUM_HEADS] = {NULL};
    struct matrix *dV_head[NUM_HEADS] = {NULL};
    struct matrix *dS_head[NUM_HEADS] = {NULL};
    struct matrix *dQ_head[NUM_HEADS] = {NULL};
    struct matrix *dK_head[NUM_HEADS] = {NULL};
    struct matrix *dX_head[NUM_HEADS] = {NULL};

    *dBlockInput = createMatrix(T, 256);

    if(*dBlockInput == NULL) return 0;

    // Start with the residual-path gradient.
    for(int i = 0; i < T * 256; i++){
        (*dBlockInput)->data[i] = dH_res->data[i];
    }

    for(int head = 0; head < NUM_HEADS; head++){

        dO_head[head] = createMatrix(T, 64);
        dWq_out[head] = createMatrix(256, 64);
        dWk_out[head] = createMatrix(256, 64);
        dWv_out[head] = createMatrix(256, 64);
        dX_head[head] = createMatrix(T, 256);

        if(dO_head[head] == NULL ||
           dWq_out[head] == NULL ||
           dWk_out[head] == NULL ||
           dWv_out[head] == NULL ||
           dX_head[head] == NULL){
            return 0;
        }

        // Split the concatenated gradient into this head.
        for(int i = 0; i < T; i++){
            for(int j = 0; j < 64; j++){
                dO_head[head]->data[i * 64 + j] =
                    dO_cat->data[i * 256 + head * 64 + j];
            }
        }

        // dA = dO * V^T
        struct matrix *V_T = transpose(V[layer][head]);
        if(V_T == NULL) return 0;

        dA_head[head] = multiply(dO_head[head], V_T);
        freeMatrix(V_T);

        if(dA_head[head] == NULL) return 0;

        // dV = A^T * dO
        struct matrix *A_T = transpose(A[layer][head]);
        if(A_T == NULL) return 0;

        dV_head[head] = multiply(A_T, dO_head[head]);
        freeMatrix(A_T);

        if(dV_head[head] == NULL) return 0;

        // Backpropagate through row-wise softmax.
        dS_head[head] = softmaxBackward(A[layer][head], dA_head[head]);

        if(dS_head[head] == NULL) return 0;

        // Backpropagate through QK^T / sqrt(64).
        dQ_head[head] = createMatrix(T, 64);
        dK_head[head] = createMatrix(T, 64);

        if(dQ_head[head] == NULL || dK_head[head] == NULL){
            return 0;
        }

        attentionScoreBackward(Q[layer][head], K[layer][head], dS_head[head], dQ_head[head], dK_head[head]);

        // Backpropagate through Q, K and V projections.
        qkvBackward(X, Wq[layer][head], Wk[layer][head], Wv[layer][head], dQ_head[head], dK_head[head], dV_head[head], dWq_out[head], dWk_out[head], dWv_out[head], dX_head[head]);

        // Add this head's input gradient.
        for(int i = 0; i < T * 256; i++){
            (*dBlockInput)->data[i] += dX_head[head]->data[i];
        }

        //printf("Layer %d head %d backward: OK\n", layer, head);
        //printf("  dQ: %d x %d | dK: %d x %d | dV: %d x %d\n", dQ_head[head]->rows, dQ_head[head]->cols, dK_head[head]->rows, dK_head[head]->cols, dV_head[head]->rows, dV_head[head]->cols);
      }

    //printf("Layer %d attention input gradient: %d x %d\n", layer, (*dBlockInput)->rows, (*dBlockInput)->cols);

    // Free internal temporary gradients.
    for(int head = 0; head < NUM_HEADS; head++){
        freeMatrix(dO_head[head]);
        freeMatrix(dA_head[head]);
        freeMatrix(dV_head[head]);
        freeMatrix(dS_head[head]);
        freeMatrix(dQ_head[head]);
        freeMatrix(dK_head[head]);
        freeMatrix(dX_head[head]);
    }

    return 1;
}

//FUNCTION FOR TRAINING

float trainOneSequence(uint32_t *chunk, uint32_t chunk_len){

    // Validate sequence
    if(chunk == NULL || chunk_len < 2 || chunk_len > 513){
        printf("Invalid training sequence\n");
        return NAN;
    }

    // 1. Separate input and target tokens
    uint32_t input_count = chunk_len - 1;

    uint32_t *input = chunk;
    uint32_t *targets = chunk + 1;


    // 2. Reset activations according to input length
    resetActivations((int)input_count);

    // 3. Forward pass
    forward(input, input_count);

    // 4. Calculate vocabulary logits
    struct matrix *temp_logits = multiply(Norm_final[2], W_vocab);

    if(temp_logits == NULL){
        printf("Logits calculation failed\n");
        return NAN;
    }
    assign(logits, temp_logits);
    freeMatrix(temp_logits);

    // 5. Calculate cross-entropy loss

    float loss = crossEntropyLoss(logits, targets);

    printf("Training sequence length: %u\n", input_count);
    printf("Training loss: %f\n", loss);

    // Calculate gradient with respect to logits
    struct matrix *dLogits = crossEntropyGradient(logits, targets);

    if(dLogits == NULL){
      printf("Logits gradient failed\n");
      return NAN;
    }

    // Allocate vocabulary gradients
    struct matrix *dW_vocab = createMatrix(256, VOCAB_SIZE);
    struct matrix *dH_vocab = createMatrix(input_count, 256);

    // Backpropagate through vocabulary projection
    if(!backwardVocabulary(Norm_final[2], W_vocab, dLogits, dW_vocab, dH_vocab)){
      printf("Vocabulary backward pass failed\n");
      return NAN;
    }
    //printf("dW_vocab dimensions: %d x %d\n", dW_vocab->rows, dW_vocab->cols);

    //printf("dH_vocab dimensions: %d x %d\n", dH_vocab->rows, dH_vocab->cols);


    // BACKPROPAGATION THROUGH FINAL LAYER NORMALIZATION

    struct matrix *dZ2 = createMatrix(input_count, 256);
    struct matrix *dGamma2 = createMatrix(1, 256);
    struct matrix *dBeta2 = createMatrix(1, 256);

    if(dZ2 == NULL || dGamma2 == NULL || dBeta2 == NULL){
      printf("LayerNorm gradient allocation failed\n");
      return NAN;
    }

    if(!layerNormBackward(Z2[2], gamma2[2], dH_vocab, dZ2, dGamma2, dBeta2)){
    printf("Final LayerNorm backward failed\n");
    return NAN;
    }

    //printf("dZ2 dimensions: %d x %d\n", dZ2->rows, dZ2->cols);
    //printf("dGamma2 dimensions: %d x %d\n", dGamma2->rows, dGamma2->cols);
    //printf("dBeta2 dimensions: %d x %d\n", dBeta2->rows, dBeta2->cols);

    // SPLIT THE RESIDUAL GRADIENT

    struct matrix *dFFN_out = createMatrix(input_count, 256);
    struct matrix *dNorm_res = createMatrix(input_count, 256);

    assign(dFFN_out, dZ2);
    assign(dNorm_res, dZ2);


    // ALLOCATE FFN PARAMETER GRADIENTS

    struct matrix *dW1 = createMatrix(256, 1024);
    struct matrix *dB1 = createMatrix(1, 1024);

    struct matrix *dW2 = createMatrix(1024, 256);
    struct matrix *dB2 = createMatrix(1, 256);

    struct matrix *dNorm_res_FFN = createMatrix(input_count, 256);


    // FFN BACKWARD PASS

    if(!ffnBackward(Norm_res[2],Z1[2], Act[2], W1[2], W2[2], dFFN_out, dW1, dB1, dW2, dB2, dNorm_res_FFN)){
      printf("FFN backward failed\n");
      return NAN;
    }


    // COMBINE FFN AND RESIDUAL GRADIENTS

    for(int i = 0; i < input_count * 256; i++){
      dNorm_res->data[i] += dNorm_res_FFN->data[i];
    }

    //printf("dW1 dimensions: %d x %d\n", dW1->rows, dW1->cols);
    //printf("dB1 dimensions: %d x %d\n", dB1->rows, dB1->cols);
    //printf("dW2 dimensions: %d x %d\n", dW2->rows, dW2->cols);
    //printf("dB2 dimensions: %d x %d\n", dB2->rows, dB2->cols);
    //printf("dNorm_res dimensions: %d x %d\n", dNorm_res->rows, dNorm_res->cols);

    // BACKPROPAGATION THROUGH FIRST LAYER NORMALIZATION

    struct matrix *dH_res = createMatrix(input_count, 256);

    struct matrix *dGamma1 = createMatrix(1, 256);
    struct matrix *dBeta1 = createMatrix(1, 256);

    if(dH_res == NULL || dGamma1 == NULL || dBeta1 == NULL){
      printf("First LayerNorm gradient allocation failed\n");
      return NAN;
    }

    if(!layerNormBackward(H_res[2], gamma1[2], dNorm_res, dH_res, dGamma1, dBeta1)){
      printf("First LayerNorm backward failed\n");
      return NAN;
    }

    //printf("dH_res dimensions: %d x %d\n", dH_res->rows, dH_res->cols); 
    //printf("dGamma1 dimensions: %d x %d\n", dGamma1->rows, dGamma1->cols);
    //printf("dBeta1 dimensions: %d x %d\n", dBeta1->rows, dBeta1->cols);

    // Backward through attention output projection

    struct matrix *dO_proj = createMatrix(input_count, 256);
    assign(dO_proj, dH_res);

    struct matrix *O_cat_T = transpose(O_cat[2]);
    struct matrix *dWo_temp = multiply(O_cat_T, dO_proj);

    struct matrix *dWo = createMatrix(256, 256);
    assign(dWo, dWo_temp);

    struct matrix *Wo_T = transpose(Wo[2]);
    struct matrix *dO_cat_temp = multiply(dO_proj, Wo_T);

    struct matrix *dO_cat = createMatrix(input_count, 256);
    assign(dO_cat, dO_cat_temp);

    //printf("dWo dimensions: %d x %d\n", dWo->rows, dWo->cols);
    //printf("dO_cat dimensions: %d x %d\n", dO_cat->rows, dO_cat->cols);

    // Split concatenated gradient into individual head gradients

    struct matrix *dO_head[NUM_HEADS];

    for(int head = 0; head < NUM_HEADS; head++){

      dO_head[head] = createMatrix(input_count, 64);

      for(int i = 0; i < input_count; i++){
        for(int j = 0; j < 64; j++){
            dO_head[head]->data[i * 64 + j] = dO_cat->data[i * 256 + head * 64 + j];
          }
        }
      //printf("dO_head[%d] dimensions: %d x %d\n",
      //     head,
      //     dO_head[head]->rows,
      //     dO_head[head]->cols);
    }

    struct matrix *dA_head[NUM_HEADS];
    struct matrix *dV_head[NUM_HEADS];

    for(int head = 0; head < NUM_HEADS; head++){

      // dA = dO * V transpose
      struct matrix *V_T = transpose(V[2][head]);

      struct matrix *dA_temp = multiply(dO_head[head], V_T);

      dA_head[head] = createMatrix(input_count, input_count);
      assign(dA_head[head], dA_temp);

      // dV = A transpose * dO
      struct matrix *A_T = transpose(A[2][head]);

      struct matrix *dV_temp = multiply(A_T, dO_head[head]);

      dV_head[head] = createMatrix(input_count, 64);
      assign(dV_head[head], dV_temp);

      //printf("dA_head[%d] dimensions: %d x %d\n", head, dA_head[head]->rows, dA_head[head]->cols);
      //printf("dV_head[%d] dimensions: %d x %d\n", head, dV_head[head]->rows, dV_head[head]->cols);

      freeMatrix(V_T);
      freeMatrix(dA_temp);
      freeMatrix(A_T);
      freeMatrix(dV_temp);
    }

    struct matrix *dS_head[NUM_HEADS];
    for(int head = 0; head < NUM_HEADS; head++){
      dS_head[head] = softmaxBackward( A[2][head], dA_head[head]);
      //printf("dS_head[%d] dimensions: %d x %d\n", head, dS_head[head]->rows, dS_head[head]->cols);
    }

    struct matrix *dQ_head[NUM_HEADS];
    struct matrix *dK_head[NUM_HEADS];

    for(int head = 0; head < NUM_HEADS; head++){
      dQ_head[head] = createMatrix(input_count, 64);
      dK_head[head] = createMatrix(input_count, 64);
      attentionScoreBackward(Q[2][head], K[2][head], dS_head[head], dQ_head[head], dK_head[head]);
      //printf("dQ_head[%d] dimensions: %d x %d\n", head, dQ_head[head]->rows, dQ_head[head]->cols);
      //printf("dK_head[%d] dimensions: %d x %d\n", head, dK_head[head]->rows, dK_head[head]->cols);
    }

    struct matrix *dWq_head[NUM_HEADS];
    struct matrix *dWk_head[NUM_HEADS];
    struct matrix *dWv_head[NUM_HEADS];
    struct matrix *dX_head[NUM_HEADS];

    for(int head = 0; head < NUM_HEADS; head++){

      dWq_head[head] = createMatrix(256, 64);
      dWk_head[head] = createMatrix(256, 64);
      dWv_head[head] = createMatrix(256, 64);
      dX_head[head] = createMatrix(input_count, 256);

      qkvBackward(Norm_final[1], Wq[2][head], Wk[2][head], Wv[2][head], dQ_head[head], dK_head[head], dV_head[head], dWq_head[head], dWk_head[head], dWv_head[head], dX_head[head]);

      //printf("dWq_head[%d]: %d x %d\n", head, dWq_head[head]->rows, dWq_head[head]->cols);
      //printf("dWk_head[%d]: %d x %d\n", head, dWk_head[head]->rows, dWk_head[head]->cols);
      //printf("dWv_head[%d]: %d x %d\n", head, dWv_head[head]->rows, dWv_head[head]->cols);
      //printf("dX_head[%d]: %d x %d\n", head, dX_head[head]->rows, dX_head[head]->cols);
    }

    struct matrix *dBlockInput = createMatrix(input_count, 256);
    for(int i = 0; i < input_count * 256; i++){
      dBlockInput->data[i] = dH_res->data[i];

      for(int head = 0; head < NUM_HEADS; head++){
        dBlockInput->data[i] += dX_head[head]->data[i];
      }
    }

    //printf("dBlockInput dimensions: %d x %d\n", dBlockInput->rows, dBlockInput->cols);

    struct matrix *dZ2_1 = createMatrix(input_count, 256);
    struct matrix *dGamma2_1 = createMatrix(1, 256);
    struct matrix *dBeta2_1 = createMatrix(1, 256);

    layerNormBackward(Z2[1], gamma2[1], dBlockInput, dZ2_1, dGamma2_1, dBeta2_1);

    //printf("Block 1 dZ2: %d x %d\n", dZ2_1->rows, dZ2_1->cols);
    //printf("Block 1 dGamma2: %d x %d\n", dGamma2_1->rows, dGamma2_1->cols);
    //printf("Block 1 dBeta2: %d x %d\n", dBeta2_1->rows, dBeta2_1->cols);

    struct matrix *dW1_1 = createMatrix(256, 1024);
    struct matrix *dB1_1 = createMatrix(1, 1024);
    struct matrix *dW2_1 = createMatrix(1024, 256);
    struct matrix *dB2_1 = createMatrix(1, 256);
    struct matrix *dNormRes_1 = createMatrix(input_count, 256);
      
    ffnBackward(Norm_res[1], Z1[1], Act[1], W1[1], W2[1], dZ2_1, dW1_1, dB1_1, dW2_1, dB2_1, dNormRes_1);

    //printf("Block 1 dW1: %d x %d\n", dW1_1->rows, dW1_1->cols);
    //printf("Block 1 dB1: %d x %d\n", dB1_1->rows, dB1_1->cols);
    //printf("Block 1 dW2: %d x %d\n", dW2_1->rows, dW2_1->cols);
    //printf("Block 1 dB2: %d x %d\n", dB2_1->rows, dB2_1->cols);
    //printf("Block 1 dNormRes: %d x %d\n", dNormRes_1->rows, dNormRes_1->cols);

    struct matrix *dHRes_1 = createMatrix(input_count, 256);
    for(int i = 0; i < input_count * 256; i++){
      dHRes_1->data[i] = dNormRes_1->data[i] + dZ2_1->data[i];
    }

    //printf("Block 1 dHRes: %d x %d\n", dHRes_1->rows, dHRes_1->cols);

    struct matrix *dH_res_1 = createMatrix(input_count, 256);
    struct matrix *dGamma1_1 = createMatrix(1, 256);
    struct matrix *dBeta1_1 = createMatrix(1, 256);

    layerNormBackward(H_res[1], gamma1[1], dHRes_1, dH_res_1, dGamma1_1, dBeta1_1);

    //printf("Block 1 first LN dH_res: %d x %d\n", dH_res_1->rows, dH_res_1->cols);
    //printf("Block 1 first LN dGamma: %d x %d\n", dGamma1_1->rows, dGamma1_1->cols);
    //printf("Block 1 first LN dBeta: %d x %d\n", dBeta1_1->rows, dBeta1_1->cols);

    struct matrix *dWo_1 = createMatrix(256, 256);
    struct matrix *dO_cat_1 = createMatrix(input_count, 256);
    struct matrix *O_cat_1_T = transpose(O_cat[1]);
    struct matrix *Wo_1_T = transpose(Wo[1]);

    struct matrix *temp_dWo_1 = multiply(O_cat_1_T, dH_res_1);
    struct matrix *temp_dO_cat_1 = multiply(dH_res_1, Wo_1_T);

    if(O_cat_1_T == NULL || Wo_1_T == NULL || temp_dWo_1 == NULL || temp_dO_cat_1 == NULL){
      printf("Block 1 output projection backward failed\n");
      return NAN;
    }

    assign(dWo_1, temp_dWo_1);
    assign(dO_cat_1, temp_dO_cat_1);

    //printf("Block 1 dWo: %d x %d\n", dWo_1->rows, dWo_1->cols);
    //printf("Block 1 dO_cat: %d x %d\n", dO_cat_1->rows, dO_cat_1->cols);

    // BACKPROPAGATION THROUGH BLOCK 1 ATTENTION HEADS

    struct matrix *dWq_1[NUM_HEADS] = {NULL};
    struct matrix *dWk_1[NUM_HEADS] = {NULL};
    struct matrix *dWv_1[NUM_HEADS] = {NULL};
    struct matrix *dBlockInput_1 = NULL;

    if(!attentionHeadsBackward(1, Norm_final[0], dH_res_1, dO_cat_1, dWq_1, dWk_1, dWv_1, &dBlockInput_1)){
      printf("Block 1 attention heads backward failed\n");
      return NAN;
    }

    //for(int head = 0; head < NUM_HEADS; head++){
    //  printf("Block 1 dWq[%d]: %d x %d\n", head, dWq_1[head]->rows, dWq_1[head]->cols);
    //  printf("Block 1 dWk[%d]: %d x %d\n", head, dWk_1[head]->rows, dWk_1[head]->cols);
    //  printf("Block 1 dWv[%d]: %d x %d\n", head, dWv_1[head]->rows, dWv_1[head]->cols);
    //}

    //printf("Block 1 complete input gradient: %d x %d\n", dBlockInput_1->rows, dBlockInput_1->cols);

    // ============================================================
    // BLOCK 0: FINAL LAYER NORMALIZATION BACKWARD
    // ============================================================

    struct matrix *dZ2_0 = createMatrix(input_count, 256);
    struct matrix *dGamma2_0 = createMatrix(1, 256);
    struct matrix *dBeta2_0 = createMatrix(1, 256);

    if(dZ2_0 == NULL || dGamma2_0 == NULL || dBeta2_0 == NULL){
      printf("Block 0 final LayerNorm allocation failed\n");
      return NAN;
    }

    if(!layerNormBackward( Z2[0], gamma2[0], dBlockInput_1, dZ2_0, dGamma2_0, dBeta2_0)){
      printf("Block 0 final LayerNorm backward failed\n");
      return NAN;
    }

    //printf("Block 0 dZ2: %d x %d\n", dZ2_0->rows, dZ2_0->cols);


    // ============================================================
    // BLOCK 0: FFN BACKWARD
    // ============================================================

    struct matrix *dW1_0 = createMatrix(256, 1024);
    struct matrix *dB1_0 = createMatrix(1, 1024);
    struct matrix *dW2_0 = createMatrix(1024, 256);
    struct matrix *dB2_0 = createMatrix(1, 256);
    struct matrix *dNormRes_0 = createMatrix(input_count, 256);

    if(!ffnBackward(Norm_res[0], Z1[0], Act[0], W1[0], W2[0], dZ2_0, dW1_0, dB1_0, dW2_0, dB2_0, dNormRes_0)){
      printf("Block 0 FFN backward failed\n");
      return NAN;
    }

    //printf("Block 0 dW1: %d x %d\n", dW1_0->rows, dW1_0->cols);
    //printf("Block 0 dB1: %d x %d\n", dB1_0->rows, dB1_0->cols);
    //printf("Block 0 dW2: %d x %d\n", dW2_0->rows, dW2_0->cols);
    //printf("Block 0 dB2: %d x %d\n", dB2_0->rows, dB2_0->cols);


    // ============================================================
    // BLOCK 0: FFN + RESIDUAL GRADIENT
    // ============================================================

    struct matrix *dHRes_0 = createMatrix(input_count, 256);

    if(dHRes_0 == NULL){
      printf("Block 0 residual gradient allocation failed\n");
      return NAN;
    }

    for(int i = 0; i < input_count * 256; i++){
      dHRes_0->data[i] = dNormRes_0->data[i] + dZ2_0->data[i];
    }

    //printf("Block 0 dHRes: %d x %d\n", dHRes_0->rows, dHRes_0->cols);


    // ============================================================
    // BLOCK 0: FIRST LAYER NORMALIZATION BACKWARD
    // ============================================================

    struct matrix *dH_res_0 = createMatrix(input_count, 256);
    struct matrix *dGamma1_0 = createMatrix(1, 256);
    struct matrix *dBeta1_0 = createMatrix(1, 256);

    if(!layerNormBackward( H_res[0], gamma1[0], dHRes_0, dH_res_0, dGamma1_0, dBeta1_0)){
      printf("Block 0 first LayerNorm backward failed\n");
      return NAN;
    }

    //printf("Block 0 first LN dH_res: %d x %d\n", dH_res_0->rows, dH_res_0->cols);


    // ============================================================
    // BLOCK 0: ATTENTION OUTPUT PROJECTION BACKWARD
    // ============================================================

    struct matrix *dWo_0 = createMatrix(256, 256);
    struct matrix *dO_cat_0 = createMatrix(input_count, 256);
    struct matrix *O_cat_0_T = transpose(O_cat[0]);
    struct matrix *Wo_0_T = transpose(Wo[0]);
    struct matrix *temp_dWo_0 = multiply(O_cat_0_T, dH_res_0);
    struct matrix *temp_dO_cat_0 = multiply(dH_res_0, Wo_0_T);

    if(dWo_0 == NULL || dO_cat_0 == NULL || temp_dWo_0 == NULL || temp_dO_cat_0 == NULL){
      printf("Block 0 output projection backward failed\n");
      return NAN;
    }

    assign(dWo_0, temp_dWo_0);
    assign(dO_cat_0, temp_dO_cat_0);

    //printf("Block 0 dWo: %d x %d\n", dWo_0->rows, dWo_0->cols);
    //printf("Block 0 dO_cat: %d x %d\n", dO_cat_0->rows, dO_cat_0->cols);

    freeMatrix(O_cat_0_T);
    freeMatrix(Wo_0_T);
    freeMatrix(temp_dWo_0);
    freeMatrix(temp_dO_cat_0);


    // ============================================================
    // BLOCK 0: ATTENTION HEADS BACKWARD
    // ============================================================

    struct matrix *dWq_0[NUM_HEADS] = {NULL};
    struct matrix *dWk_0[NUM_HEADS] = {NULL};
    struct matrix *dWv_0[NUM_HEADS] = {NULL};

    struct matrix *dBlockInput_0 = NULL;

    if(!attentionHeadsBackward(0, H, dH_res_0, dO_cat_0, dWq_0, dWk_0, dWv_0, &dBlockInput_0)){
      printf("Block 0 attention heads backward failed\n");
      return NAN;
    }

    //printf("Block 0 complete input gradient: %d x %d\n", dBlockInput_0->rows, dBlockInput_0->cols);

    // ============================================================
    // EMBEDDING AND POSITIONAL EMBEDDING BACKWARD
    // ============================================================

    // H[t] = E[input[t]] + P[t]
    //
    // Therefore:
    // dE[input[t]] += dH[t]
    // dP[t]         += dH[t]

    struct matrix *dE = createMatrix(VOCAB_SIZE, 256);
    struct matrix *dP = createMatrix(512, 256);

    if(dE == NULL || dP == NULL){
      printf("Embedding gradient allocation failed\n");
      return NAN;
    }

    // Initialize gradients.
    for(int i = 0; i < VOCAB_SIZE * 256; i++){
      dE->data[i] = 0.0f;
    }

    for(int i = 0; i < 512 * 256; i++){
      dP->data[i] = 0.0f;
    }

    for(int t = 0; t < input_count; t++){

      uint32_t token_id = input[t];

      if(token_id >= VOCAB_SIZE){
        printf("Invalid token ID: %u\n", token_id);
        return NAN;
      }

      for(int j = 0; j < 256; j++){

        float gradient = dBlockInput_0->data[t * 256 + j];

        // Accumulate because the same token can occur multiple times.
        dE->data[token_id * 256 + j] += gradient;

        // Each sequence position has its own positional embedding.
        dP->data[t * 256 + j] += gradient;
      }
    }

    //printf("Embedding dE: %d x %d\n", dE->rows, dE->cols);
    //printf("Positional embedding dP: %d x %d\n", dP->rows, dP->cols);

    /*
    // ============================================================
    // FINITE DIFFERENCE GRADIENT VERIFICATION
    // ============================================================

    printf("\n\n");
    printf("============================================\n");
    printf("       NUMERICAL GRADIENT VERIFICATION\n");
    printf("============================================\n");

    // Vocabulary projection
    checkGradient(W_vocab, dW_vocab, input, targets, input_count, "W_vocab");

    // Block 2 FFN
    checkGradient(W1[2], dW1, input, targets, input_count, "W1[2]");
    checkGradient(W2[2], dW2, input, targets, input_count, "W2[2]");

    // Block 2 attention output projection
    checkGradient(Wo[2], dWo, input, targets, input_count, "Wo[2]");

    // Block 2 query, key and value projections
    checkGradient(Wq[2][0], dWq_head[0], input, targets, input_count, "Wq[2][0]");

    checkGradient(Wk[2][0], dWk_head[0], input, targets, input_count, "Wk[2][0]");
    checkGradient(Wv[2][0], dWv_head[0], input, targets, input_count, "Wv[2][0]");

    // Block 2 LayerNorm
    checkGradient(gamma2[2], dGamma2, input, targets, input_count, "gamma2[2]");

    // Embeddings
    checkGradient(E, dE, input, targets, input_count, "Embedding E");

    checkGradient(P, dP, input, targets, input_count, "Positional embedding P");

    printf("\n============================================\n");
    printf("       GRADIENT VERIFICATION FINISHED\n");
    printf("============================================\n");

    */
    //printf("\n====================================\n");
    //printf("FULL BACKPROPAGATION COMPLETED\n");
    //printf("====================================\n");

    // ==========================================
    // APPLY ADAMW UPDATES
    // ==========================================

    adam_timestep++;

    // Decoder block 2
    updateDecoderBlock(2, dWq_head, dWk_head, dWv_head, dWo, dW1, dB1, dW2, dB2, dGamma1, dBeta1, dGamma2, dBeta2);

    // Decoder block 1
    updateDecoderBlock(1, dWq_1, dWk_1, dWv_1, dWo_1, dW1_1, dB1_1, dW2_1, dB2_1, dGamma1_1, dBeta1_1, dGamma2_1, dBeta2_1);

    // Decoder block 0
    updateDecoderBlock(0, dWq_0, dWk_0, dWv_0, dWo_0, dW1_0, dB1_0, dW2_0, dB2_0, dGamma1_0, dBeta1_0, dGamma2_0, dBeta2_0);

    // Vocabulary projection
    adamUpdate(W_vocab, dW_vocab, &adam_W_vocab, adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);

    // Token embedding
    adamUpdate(E, dE, &adam_E, adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);

    // Positional embedding
    adamUpdate( P, dP, &adam_P, adam_timestep, ADAM_LR, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, ADAM_WEIGHT_DECAY, 1);

    printf("\nAdamW update completed. Step: %d\n", adam_timestep);

    // ==========================================
    // FREE TEMPORARY GRADIENT MATRICES
    // ==========================================

    // Vocabulary
    freeMatrix(dLogits);
    freeMatrix(dW_vocab);
    freeMatrix(dH_vocab);

    // Block 2 FFN and LayerNorm
    freeMatrix(dZ2);
    freeMatrix(dGamma2);
    freeMatrix(dBeta2);

    freeMatrix(dFFN_out);
    freeMatrix(dNorm_res);

    freeMatrix(dW1);
    freeMatrix(dB1);
    freeMatrix(dW2);
    freeMatrix(dB2);
    freeMatrix(dNorm_res_FFN);

    freeMatrix(dH_res);
    freeMatrix(dGamma1);
    freeMatrix(dBeta1);

    // Block 2 projection
    freeMatrix(dO_proj);
    freeMatrix(O_cat_T);
    freeMatrix(dWo_temp);
    freeMatrix(dWo);
    freeMatrix(Wo_T);
    freeMatrix(dO_cat_temp);
    freeMatrix(dO_cat);

    // Block 2 attention heads
    for(int h = 0; h < NUM_HEADS; h++){
      freeMatrix(dO_head[h]);
      freeMatrix(dA_head[h]);
      freeMatrix(dV_head[h]);
      freeMatrix(dS_head[h]);
      freeMatrix(dQ_head[h]);
      freeMatrix(dK_head[h]);

      freeMatrix(dWq_head[h]);
      freeMatrix(dWk_head[h]);
      freeMatrix(dWv_head[h]);
      freeMatrix(dX_head[h]);
    }

    // Block 2 input gradient
    freeMatrix(dBlockInput);

    // Block 1 LayerNorm and FFN
    freeMatrix(dZ2_1);
    freeMatrix(dGamma2_1);
    freeMatrix(dBeta2_1);

    freeMatrix(dW1_1);  
    freeMatrix(dB1_1);
    freeMatrix(dW2_1);
    freeMatrix(dB2_1);
    freeMatrix(dNormRes_1);

    freeMatrix(dHRes_1);
    freeMatrix(dH_res_1);
    freeMatrix(dGamma1_1);
    freeMatrix(dBeta1_1);

    // Block 1 projection
    freeMatrix(dWo_1);
    freeMatrix(dO_cat_1);
    freeMatrix(O_cat_1_T);
    freeMatrix(Wo_1_T);
    freeMatrix(temp_dWo_1);
    freeMatrix(temp_dO_cat_1);

    // Block 1 attention
    for(int h = 0; h < NUM_HEADS; h++){
      freeMatrix(dWq_1[h]);
      freeMatrix(dWk_1[h]);
      freeMatrix(dWv_1[h]);
    }

    freeMatrix(dBlockInput_1);

    // Block 0 LayerNorm and FFN
    freeMatrix(dZ2_0);
    freeMatrix(dGamma2_0);
    freeMatrix(dBeta2_0);

    freeMatrix(dW1_0);
    freeMatrix(dB1_0);
    freeMatrix(dW2_0);
    freeMatrix(dB2_0);
    freeMatrix(dNormRes_0);

    freeMatrix(dHRes_0);
    freeMatrix(dH_res_0);
    freeMatrix(dGamma1_0);
    freeMatrix(dBeta1_0);

    // Block 0 projection
    freeMatrix(dWo_0);
    freeMatrix(dO_cat_0);

    // Block 0 attention
    for(int h = 0; h < NUM_HEADS; h++){
      freeMatrix(dWq_0[h]);
      freeMatrix(dWk_0[h]);
      freeMatrix(dWv_0[h]);
    }

    freeMatrix(dBlockInput_0);

    // Embeddings
    freeMatrix(dE);
    freeMatrix(dP);

    return loss;
}

int main(){

    srand((unsigned int)time(NULL));

    // =========================================
    // 1. LOAD TOKENIZER
    // =========================================

    BPETokenizer tokenizer = {0};

    if (!bpe_load(&tokenizer, "tokenizer.bpe")) {
        printf("Tokenizer loading failed\n");
        return 1;
    }

    // =========================================
    // 2. CONSTRUCT VOCABULARY
    // =========================================

    struct Token *vocab = calloc(tokenizer.vocab_size, sizeof(struct Token));

    if(!vocab){
        printf("Memory allocation failed\n");
        bpe_free(&tokenizer);
        return 1;
    }

    construct_vocabulary(vocab);

    // =========================================
    // 3. LOAD CORPUS
    // =========================================

    size_t corpus_token_count = 0;

    uint32_t *corpus_tokens = loadCorpus(&tokenizer, "C:/Users/USER/Desktop/c projects/corpus.txt", &corpus_token_count);

    if (corpus_tokens == NULL) {
        printf("Corpus loading failed.\n");
        free(vocab);
        bpe_free(&tokenizer);
        return 1;
    }

    printf("Total token IDs: %zu\n", corpus_token_count);

    int invalid_tokens = 0;

    for (size_t i = 0; i < corpus_token_count; i++) {
        if (corpus_tokens[i] >= tokenizer.vocab_size) {
            invalid_tokens++;
        }
    }

    printf("Invalid token IDs: %d\n", invalid_tokens);

    if(invalid_tokens > 0){
        printf("Invalid token IDs detected. Training aborted.\n");
        free(corpus_tokens);
        free(vocab);
        bpe_free(&tokenizer);
        return 1;
    }

    if (corpus_token_count < 2) {
        printf("Corpus contains insufficient tokens.\n");
        free(corpus_tokens);
        free(vocab);
        bpe_free(&tokenizer);
        return 1;
    }

    // =========================================
    // 4. INITIALIZE ALL MODEL PARAMETERS
    // =========================================

    // Token embedding matrix
    E = createMatrix(5000, 256);
    gaussian_init(E);

    // Positional embedding matrix
    int contextLength = 512;

    P = createMatrix(contextLength, 256);
    gaussian_init(P);

    // Vocabulary projection
    W_vocab = createMatrix(256, 5000);
    gaussian_init(W_vocab);

    // Decoder parameters
    for(int i = 0; i < NUM_DECODERS; i++){

        // Attention parameters
        for(int j = 0; j < NUM_HEADS; j++){

            Wq[i][j] = createMatrix(256, 64);
            gaussian_init(Wq[i][j]);

            Wk[i][j] = createMatrix(256, 64);
            gaussian_init(Wk[i][j]);

            Wv[i][j] = createMatrix(256, 64);
            gaussian_init(Wv[i][j]);
        }

        // Attention output projection
        Wo[i] = createMatrix(256, 256);
        gaussian_init(Wo[i]);

        // Feed-forward network
        W1[i] = createMatrix(256, 1024);
        W2[i] = createMatrix(1024, 256);

        gaussian_init(W1[i]);
        gaussian_init(W2[i]);

        B1[i] = createMatrix(1, 1024);
        B2[i] = createMatrix(1, 256);

        // Layer normalization parameters
        gamma1[i] = createMatrix(1, 256);
        beta1[i] = createMatrix(1, 256);

        gamma2[i] = createMatrix(1, 256);
        beta2[i] = createMatrix(1, 256);

        for(int j = 0; j < 256; j++){

            gamma1[i]->data[j] = 1.0f;
            gamma2[i]->data[j] = 1.0f;
        }
    }

    

    // =========================================
    // CHECKING IF MODEL WEIGHTS EXIST
    // =========================================

    int model_loaded = loadModel("model.bin");

    if(model_loaded){
        printf("\nExisting trained model loaded!\n");
    }
    else{
        printf("\nNo saved model found. Training from scratch...\n");
    }

    // =========================================
    // 5. ASK WHETHER TO TRAIN
    // =========================================

    int retrain = 0;

    if(model_loaded){

        char choice;

        printf("\nDo you want to retrain the model? (y/n): ");
        scanf(" %c", &choice);

        if(choice == 'y' || choice == 'Y'){
            retrain = 1;
        }
    }
    else{
        retrain = 1;
    }

    // =========================================
    // 6. TRAINING
    // =========================================

    
if(retrain){

    // Initialize Adam only when training
    initializeAdam();

    printf("Adam optimizer initialized successfully.\n");

    int epochs = 3;

    printf("Training for %d epochs...\n", epochs);

    for(int epoch = 0; epoch < epochs; epoch++){

        printf("\n========== EPOCH %d ==========\n", epoch + 1);

        size_t offset = 0;
        int chunks_trained = 0;
        float total_loss = 0.0f;

        while(offset + 1 < corpus_token_count){

            size_t chunk_len = corpus_token_count - offset;

            if(chunk_len > 513){
                chunk_len = 513;
            }

            float loss = trainOneSequence(
                &corpus_tokens[offset],
                (uint32_t)chunk_len
            );

            if(!isfinite(loss)){
                printf("Training failed at chunk %d.\n",
                    chunks_trained + 1);
                break;
            }

            total_loss += loss;
            chunks_trained++;

            if(chunks_trained % 10 == 0){
                printf("Epoch %d | Chunk %d | Average Loss: %.6f\n",
                    epoch + 1,
                    chunks_trained,
                    total_loss / chunks_trained
                );
            }

            offset += 512;
        }

        if(chunks_trained > 0){
            printf("Epoch %d completed | Average Loss: %.6f\n",
                epoch + 1,
                total_loss / chunks_trained
            );
        }
    }

    // =========================================
    // SAVE TRAINED MODEL
    // =========================================

    if(saveModel("model.bin")){
        printf("\nModel parameters saved successfully!\n");
    }
    else{
        printf("\nModel saving failed!\n");
    }
}



    // =========================================
    // 8. RELEASE CORPUS MEMORY
    // =========================================

    free(corpus_tokens);
    corpus_tokens = NULL;

    // =========================================
    // 9. ACCEPT USER PROMPT
    // =========================================

    char context[4096];

    printf("Enter the input:\n");

    if(fgets(context, sizeof(context), stdin) == NULL){

        printf("Input Failed\n");

        free(vocab);
        bpe_free(&tokenizer);

        return 1;
    }

    context[strcspn(context, "\n")] = '\0';

    // =========================================
    // 10. TOKENIZE PROMPT
    // =========================================

    uint32_t *tokens = NULL;

    size_t token_count = 0;

    if(!bpe_encode(&tokenizer, (unsigned char *)context, strlen(context), &tokens, &token_count)){

        printf("BPE encoding failed\n");

        free(vocab);
        bpe_free(&tokenizer);

        return 1;
    }

    if(token_count == 0 || token_count > 512){

        printf("Prompt must contain between 1 and 512 tokens.\n");

        free(tokens);
        free(vocab);
        bpe_free(&tokenizer);

        return 1;
    }

    printf("\nEncoded token IDs:\n");

    for(size_t i = 0; i < token_count; i++){
        printf("%u ", tokens[i]);
    }

    printf("Total tokens: %zu\n", token_count);

    // =========================================
    // 11. GENERATION
    // =========================================

    int max_new_tokens = 100;

    for(int step = 0; step < max_new_tokens; step++){

        if(token_count >= 512){
            printf("Context limit reached.\n");
            break;
        }

        // Allocate/reset temporary activations
        resetActivations((int)token_count);

        // Forward pass using TRAINED parameters
        forward(tokens, (uint32_t)token_count);

        // Vocabulary projection
        struct matrix *temp_logits = multiply(Norm_final[2], W_vocab);

        if(temp_logits == NULL){
            printf("Logits calculation failed\n");
            break;
        }

        assign(logits, temp_logits);

        freeMatrix(temp_logits);

        // Extract logits from final sequence position
        struct matrix *last_logits =
            createMatrix(1, VOCAB_SIZE);

        if(last_logits == NULL){
            printf("Logits allocation failed\n");
            break;
        }

        int last_row = logits->rows - 1;

        for(int j = 0; j < VOCAB_SIZE; j++){
            last_logits->data[j] =
                logits->data[last_row * logits->cols + j];
        }

        // Softmax
        struct matrix *probs = softmax(last_logits);

        if(probs == NULL){
            printf("Softmax failed\n");
            freeMatrix(last_logits);
            break;
        }

        // Greedy decoding
        uint32_t next_token = 0;

        float max_prob = probs->data[0];

        for(int j = 1; j < VOCAB_SIZE; j++){

            if(probs->data[j] > max_prob){
                max_prob = probs->data[j];
                next_token = j;
            }
        }

        printf("Generated token ID: %u\n", next_token);

        freeMatrix(last_logits);
        freeMatrix(probs);

        // Append generated token
        uint32_t *new_tokens = realloc(tokens, (token_count + 1) * sizeof(uint32_t));

        if(new_tokens == NULL){
            printf("Memory allocation failed\n");
            break;
        }

        tokens = new_tokens;
        tokens[token_count] = next_token;
        token_count++;

        // Decode complete sequence
        unsigned char *decoded = NULL;

        size_t decoded_len = 0;

        if(bpe_decode(&tokenizer, tokens, token_count, &decoded, &decoded_len)){
            printf("Generated text: ");
            fwrite(decoded, 1, decoded_len, stdout);
            printf("\n");
            free(decoded);
        }
    }

    // =========================================
    // 12. CLEANUP
    // =========================================

    free(tokens);
    free(vocab);

    bpe_free(&tokenizer);

    return 0;
}
