/* Inference for Llama-2 Transformer model in pure C, int8 quantized forward pass. */

#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#if defined _WIN32
    #include "win.h"
    #include <windows.h>
    #include <psapi.h>
#else
    #include <unistd.h>
    #include <sys/mman.h>
    #include <sys/resource.h>
    #if defined __APPLE__
        #include <mach/mach.h>
    #endif
#endif

#ifdef _OPENMP
    #include <omp.h>
#endif
#if defined(__ARM_NEON)
    #include <arm_neon.h>
#endif

// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights

// ----------------------------------------------------------------------------
// Profiling utilities: speed, memory, and LLM generation metrics (summary only)

typedef enum {
    STEP_BUILD_TRANSFORMER = 0,
    STEP_READ_CHECKPOINT,
    STEP_MEMORY_MAP_WEIGHTS,
    STEP_DEQUANTIZE_EMBEDDINGS,
    STEP_MALLOC_RUN_STATE,
    STEP_BUILD_TOKENIZER,
    STEP_BUILD_SAMPLER,
    STEP_GENERATE_OR_CHAT,
    STEP_ENCODE,
    STEP_ENCODE_SORT_VOCAB,
    STEP_ENCODE_UTF8,
    STEP_ENCODE_BPE_MERGE,
    STEP_FORWARD,
    STEP_TOKEN_EMBEDDING,
    STEP_ATT_RMSNORM,
    STEP_QUANTIZE,
    STEP_Q_MATMUL,
    STEP_K_MATMUL,
    STEP_V_MATMUL,
    STEP_ROPE,
    STEP_MULTIHEAD_ATT,
    STEP_ATT_OUT_MATMUL,
    STEP_ATT_RESIDUAL,
    STEP_FFN_RMSNORM,
    STEP_FFN_W1_MATMUL,
    STEP_FFN_W3_MATMUL,
    STEP_FFN_SWIGLU,
    STEP_FFN_W2_MATMUL,
    STEP_FFN_RESIDUAL,
    STEP_FINAL_RMSNORM,
    STEP_CLASSIFIER_MATMUL,
    STEP_SAMPLE,
    STEP_SAMPLE_ARGMAX,
    STEP_SAMPLE_SOFTMAX,
    STEP_SAMPLE_MULT,
    STEP_SAMPLE_TOPP,
    STEP_DECODE,
    STEP_FREE_SAMPLER,
    STEP_FREE_TOKENIZER,
    STEP_FREE_TRANSFORMER,
    STEP_FREE_RUN_STATE,
    STEP_COUNT
} StepId;

static const char *STEP_NAMES[STEP_COUNT] = {
    "build_transformer",
    "  -> read_checkpoint",
    "    -> memory_map_weights",
    "      -> dequantize_embed",
    "  -> malloc_run_state",
    "build_tokenizer",
    "build_sampler",
    "generate / chat",
    "  -> encode",
    "    -> sort_vocab",
    "    -> utf8_tokenize",
    "    -> bpe_merge",
    "  -> forward",
    "    -> token_embedding",
    "    -> attention_rmsnorm",
    "    -> quantize",
    "    -> q_matmul",
    "    -> k_matmul",
    "    -> v_matmul",
    "    -> rope",
    "    -> multihead_attention",
    "    -> att_output_matmul",
    "    -> att_residual",
    "    -> ffn_rmsnorm",
    "    -> ffn_w1_matmul",
    "    -> ffn_w3_matmul",
    "    -> ffn_swiglu",
    "    -> ffn_w2_matmul",
    "    -> ffn_residual",
    "    -> final_rmsnorm",
    "    -> classifier_logits",
    "  -> sample",
    "    -> sample_argmax",
    "    -> sample_softmax",
    "    -> sample_mult",
    "    -> sample_topp",
    "  -> decode",
    "free_sampler",
    "free_tokenizer",
    "free_transformer",
    "  -> free_run_state"
};

typedef struct {
    unsigned long long count;
    double total_us;
    double total_rss_kb;
    long long total_delta_rss_kb;
    long max_peak_rss_kb;
} StepStats;

typedef struct {
    int prompt_tokens;
    int output_tokens;
    double ttft_us;
    double decode_us; // time elapsed from first output token to last output token
    double total_us;  // total generation time (prompt encode through last output token)
} ModelMetrics;

static FILE *g_profile_fp = NULL;
static const char *g_profile_path = "profile_q80.log";
static StepStats g_step_stats[STEP_COUNT];
static ModelMetrics g_model_metrics;

double time_in_us(void) {
    // High-resolution monotonic clock in microseconds
#if defined _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1e6 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
#endif
}

long get_current_rss_kb(void) {
    // Returns the process's current Resident Set Size (RSS) in KiB, or -1 on error
#if defined _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (long)(pmc.WorkingSetSize / 1024);
    }
    return -1;
#elif defined __APPLE__
    struct mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (long)(info.resident_size / 1024);
    }
    return -1;
#else
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[256];
    long rss_kb = -1;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", &rss_kb);
            break;
        }
    }
    fclose(fp);
    return rss_kb;
#endif
}

long get_peak_rss_kb(void) {
    // Returns the process's peak Resident Set Size (high-water mark) in KiB, or -1 on error
#if defined _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (long)(pmc.PeakWorkingSetSize / 1024);
    }
    return -1;
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
    #if defined __APPLE__
        return (long)(usage.ru_maxrss / 1024); // macOS reports bytes
    #else
        return (long)usage.ru_maxrss; // Linux/BSD report KiB
    #endif
    }
    return -1;
#endif
}

typedef struct {
    double start_us;
    long start_rss_kb;
} StepTimer;

StepTimer step_begin(void) {
    StepTimer st;
    st.start_rss_kb = get_current_rss_kb();
    st.start_us = time_in_us(); // start timer after RSS query to exclude /proc overhead
    return st;
}

void step_end(StepId id, StepTimer st) {
    double end_us = time_in_us();
    long end_rss_kb = get_current_rss_kb();
    long peak_rss_kb = get_peak_rss_kb();
    double elapsed_us = end_us - st.start_us;
    long delta_rss_kb = (st.start_rss_kb >= 0 && end_rss_kb >= 0) ? (end_rss_kb - st.start_rss_kb) : 0;

    if (id >= 0 && id < STEP_COUNT) {
        StepStats *s = &g_step_stats[id];
        s->count++;
        s->total_us += elapsed_us;
        if (end_rss_kb >= 0) {
            s->total_rss_kb += (double)end_rss_kb;
        }
        s->total_delta_rss_kb += delta_rss_kb;
        if (peak_rss_kb > s->max_peak_rss_kb) {
            s->max_peak_rss_kb = peak_rss_kb;
        }
    }
}

void profile_log_device_info(FILE *fp) {
    if (!fp) return;
#if defined(__CUDACC__)
    int dev = 0;
    struct cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    fprintf(fp, "=== DEVICE: GPU (CUDA %d: %s) ===\n", dev, prop.name);
#elif defined(_OPENMP)
    fprintf(fp, "=== DEVICE: CPU (OpenMP, %d max threads) ===\n", omp_get_max_threads());
#else
    fprintf(fp, "=== DEVICE: CPU (single-threaded) ===\n");
#endif
#if defined(__ARM_FEATURE_DOTPROD)
    fprintf(fp, "=== RUNTIME: runq.c (Q8_0 int8, group_size=%d, ARM NEON dotprod) ===\n", GS);
#elif defined(__ARM_NEON)
    fprintf(fp, "=== RUNTIME: runq.c (Q8_0 int8, group_size=%d, ARM NEON) ===\n", GS);
#else
    fprintf(fp, "=== RUNTIME: runq.c (Q8_0 int8, group_size=%d, scalar) ===\n", GS);
#endif
}

void profile_write_summary(FILE *fp) {
    if (!fp) return;

    profile_log_device_info(fp);

    // Model-level latency and throughput metrics
    fprintf(fp, "\n=== MODEL GENERATION METRICS ===\n");
    fprintf(fp, "Prompt Tokens                   : %d\n", g_model_metrics.prompt_tokens);
    fprintf(fp, "Output Tokens                   : %d\n", g_model_metrics.output_tokens);
    if (g_model_metrics.output_tokens >= 1) {
        fprintf(fp, "Time To First Token (TTFT)      : %.3f ms\n", g_model_metrics.ttft_us / 1000.0);
    } else {
        fprintf(fp, "Time To First Token (TTFT)      : N/A\n");
    }
    if (g_model_metrics.output_tokens > 1 && g_model_metrics.decode_us > 0.0) {
        double tpot_ms = (g_model_metrics.decode_us / 1000.0) / (double)(g_model_metrics.output_tokens - 1);
        double decode_tok_s = (double)(g_model_metrics.output_tokens - 1) / (g_model_metrics.decode_us / 1e6);
        fprintf(fp, "Time Per Output Token (TPOT)    : %.3f ms/tok\n", tpot_ms);
        fprintf(fp, "Decode Throughput (Tokens/Sec)  : %.2f tok/s\n", decode_tok_s);
    } else {
        fprintf(fp, "Time Per Output Token (TPOT)    : N/A\n");
        fprintf(fp, "Decode Throughput (Tokens/Sec)  : N/A\n");
    }
    if (g_model_metrics.total_us > 0.0) {
        int total_tokens = g_model_metrics.prompt_tokens + g_model_metrics.output_tokens;
        double overall_tok_s = (double)total_tokens / (g_model_metrics.total_us / 1e6);
        fprintf(fp, "Overall Throughput (Tokens/Sec) : %.2f tok/s (total %.3f ms)\n",
                overall_tok_s, g_model_metrics.total_us / 1000.0);
    }

    // Per-function and constituent sub-call summary table
    fprintf(fp, "\n=== FUNCTION & SUB-STEP PROFILE SUMMARY ===\n");
    fprintf(fp, "%-28s | %7s | %15s | %14s | %13s | %15s | %13s | %13s\n",
            "Function / Step", "Calls", "Total Time (ms)", "Avg Time (us)",
            "Avg RSS (KB)", "Total dRSS (KB)", "Avg dRSS (KB)", "Peak RSS (KB)");
    fprintf(fp, "-----------------------------+---------+-----------------+----------------+---------------+-----------------+---------------+--------------\n");
    for (int i = 0; i < STEP_COUNT; i++) {
        StepStats *s = &g_step_stats[i];
        if (s->count == 0) continue;
        double total_ms = s->total_us / 1000.0;
        double avg_us = s->total_us / (double)s->count;
        double avg_rss = s->total_rss_kb / (double)s->count;
        double avg_drss = (double)s->total_delta_rss_kb / (double)s->count;
        fprintf(fp, "%-28s | %7llu | %15.3f | %14.2f | %13.1f | %+15lld | %+13.2f | %13ld\n",
                STEP_NAMES[i], s->count, total_ms, avg_us,
                avg_rss, s->total_delta_rss_kb, avg_drss, s->max_peak_rss_kb);
    }
    fprintf(fp, "\n");
}

void profile_init(const char *log_path) {
    memset(g_step_stats, 0, sizeof(g_step_stats));
    memset(&g_model_metrics, 0, sizeof(g_model_metrics));
    if (log_path != NULL && log_path[0] != '\0') {
        g_profile_path = log_path;
    }
    g_profile_fp = fopen(g_profile_path, "w");
    if (!g_profile_fp) {
        fprintf(stderr, "Warning: could not open profile log '%s'; profiling disabled.\n", g_profile_path);
    }
}

void profile_close(void) {
    if (g_profile_fp) {
        profile_write_summary(g_profile_fp);
        fclose(g_profile_fp);
        g_profile_fp = NULL;
        fprintf(stderr, "Profile summary written to %s\n", g_profile_path);
    }
}

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
    int dim; // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers; // number of layers
    int n_heads; // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len; // max sequence length
} Config;

typedef struct {
    uint8_t* q; // quantized values
    float* s;  // scaling factors
} QuantizedTensor;

typedef struct {
    // token embedding table
    QuantizedTensor *q_tokens; // (vocab_size, dim)
    float* token_embedding_table; // same, but dequantized

    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    QuantizedTensor *wq; // (layer, dim, n_heads * head_size)
    QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
    QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    QuantizedTensor *w1; // (layer, hidden_dim, dim)
    QuantizedTensor *w2; // (layer, dim, hidden_dim)
    QuantizedTensor *w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
    QuantizedTensor xq; // quantized x (dim,)
    QuantizedTensor hq; // quantized hb (hidden_dim,)
    float *q; // query (dim,)
    float *k; // key (dim,)
    float *v; // value (dim,)
    float *att; // buffer for scores/attention values (n_heads, seq_len)
    float *logits; // output logits
    // kv cache
    float* key_cache;   // (layer, seq_len, dim)
    float* value_cache; // (layer, seq_len, dim)
} RunState;

typedef struct {
    Config config; // the hyperparameters of the architecture (the blueprint)
    TransformerWeights weights; // the weights of the model
    RunState state; // buffers for the "wave" of activations in the forward pass
    // some more state needed to properly clean up the memory mapping (sigh)
    int fd; // file descriptor for memory mapping
    float* data; // memory mapped data pointer
    ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

void malloc_run_state(RunState* s, Config* p) {
    // we calloc instead of malloc to keep valgrind happy
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x = calloc(p->dim, sizeof(float));
    s->xb = calloc(p->dim, sizeof(float));
    s->xb2 = calloc(p->dim, sizeof(float));
    s->hb = calloc(p->hidden_dim, sizeof(float));
    s->hb2 = calloc(p->hidden_dim, sizeof(float));
    s->xq = (QuantizedTensor) { .q = calloc(p->dim, sizeof(int8_t)), .s = calloc(p->dim, sizeof(float)) };
    s->hq = (QuantizedTensor) { .q = calloc(p->hidden_dim, sizeof(int8_t)), .s = calloc(p->hidden_dim, sizeof(float)) };
    s->q = calloc(p->dim, sizeof(float));
    s->k = calloc(kv_dim, sizeof(float));
    s->v = calloc(kv_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    s->key_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->k || !s->v || !s->att || !s->logits || !s->key_cache
     || !s->value_cache) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->xq.q);
    free(s->xq.s);
    free(s->hq.q);
    free(s->hq.s);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

// ----------------------------------------------------------------------------
// Quantization functions

void dequantize(QuantizedTensor *qx, float* x, int n) {
    for (int i = 0; i < n; i+=2) {
        uint8_t byte = qx->q[i / 2];
        int8_t lo = (int8_t)(byte & 0x0F) - 8;
        int8_t hi = (int8_t)(byte >> 4) - 8;
        float s = qx->s[i / GS];
        x[i]     = lo * s;
        x[i + 1] = hi * s;
    }
}

void quantize(QuantizedTensor *qx, float* x, int n) {
    int num_groups = n / GS;
    float Q_MAX = 127.0f;

    for (int group = 0; group < num_groups; group++) {

        // find the max absolute value in the current group
        float wmax = 0.0;
        for (int i = 0; i < GS; i++) {
            float val = fabs(x[group * GS + i]);
            if (val > wmax) {
                wmax = val;
            }
        }

        // calculate and write the scaling factor
        float scale = wmax / Q_MAX;
        qx->s[group] = scale;

        // calculate and write the quantized values
        for (int i = 0; i < GS; i++) {
            float quant_value = x[group * GS + i] / scale; // scale
            int8_t quantized = (int8_t) round(quant_value); // round and clamp
            qx->q[group * GS + i] = quantized;
        }
    }
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from memory pointed at *ptr */
QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
    void *p = *ptr;
    QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
    for(int i=0; i<n; i++) {
        /* map quantized int8 values */
        res[i].q = (int8_t*)p;
        p = (int8_t*)p + size_each;
        /* map scale factors */
        res[i].s = (float*)p;
        p = (float*)p + size_each / 2 / GS;
    }
    *ptr = p; // advance ptr to current position
    return res;
}

void memory_map_weights(TransformerWeights *w, Config* p, void* ptr, uint8_t shared_classifier) {
    int head_size = p->dim / p->n_heads;
    // first are the parameters that are kept in fp32 (the rmsnorm (1D) weights)
    float* fptr = (float*) ptr;
    w->rms_att_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_ffn_weight = fptr;
    fptr += p->n_layers * p->dim;
    w->rms_final_weight = fptr;
    fptr += p->dim;

    // now read all the quantized weights
    ptr = (void*)fptr;
    w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);
    // dequantize token embedding table
    StepTimer st = step_begin();
    w->token_embedding_table = malloc(p->vocab_size * p->dim * sizeof(float));
    dequantize(w->q_tokens, w->token_embedding_table, p->vocab_size * p->dim);
    step_end(STEP_DEQUANTIZE_EMBEDDINGS, st);

    w->wq = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_heads * head_size));
    w->wk = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wv = init_quantized_tensors(&ptr, p->n_layers, p->dim * (p->n_kv_heads * head_size));
    w->wo = init_quantized_tensors(&ptr, p->n_layers, (p->n_heads * head_size) * p->dim);

    w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
    w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
    w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

    w->wcls = shared_classifier ? w->q_tokens : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in magic number (uint32), has to be 0x616b3432, i.e. "ak42" in ASCII
    uint32_t magic_number;
    if (fread(&magic_number, sizeof(uint32_t), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (magic_number != 0x616b3432) { fprintf(stderr, "Bad magic number\n"); exit(EXIT_FAILURE); }
    // read in the version number (uint32), has to be 2
    int version;
    if (fread(&version, sizeof(int), 1, file) != 1) { exit(EXIT_FAILURE); }
    if (version != 3) { fprintf(stderr, "Bad version %d, need version 3\n", version); exit(EXIT_FAILURE); }
    int header_size = 256; // the header size for version 2 in bytes
    // read in the Config
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // read in flags
    uint8_t shared_classifier;
    if (fread(&shared_classifier, sizeof(uint8_t), 1, file) != 1) { exit(EXIT_FAILURE); }
    int group_size;
    if (fread(&group_size, sizeof(int), 1, file) != 1) { exit(EXIT_FAILURE); }
    GS = group_size;
    // figure out the file size
    fseek(file, 0, SEEK_END);
    *file_size = ftell(file);
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY);
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    void* weights_ptr = ((char*)*data) + header_size;
    StepTimer st = step_begin();
    memory_map_weights(weights, config, weights_ptr, shared_classifier);
    step_end(STEP_MEMORY_MAP_WEIGHTS, st);
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    StepTimer st = step_begin();
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    step_end(STEP_READ_CHECKPOINT, st);
    st = step_begin();
    malloc_run_state(&t->state, &t->config);
    step_end(STEP_MALLOC_RUN_STATE, st);
}

void free_transformer(Transformer* t) {
    free(t->weights.q_tokens);
    free(t->weights.token_embedding_table);
    free(t->weights.wq);
    free(t->weights.wk);
    free(t->weights.wv);
    free(t->weights.wo);
    free(t->weights.w1);
    free(t->weights.w2);
    free(t->weights.w3);
    if (t->weights.wcls != t->weights.q_tokens) { free(t->weights.wcls); }
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    StepTimer st = step_begin();
    free_run_state(&t->state);
    step_end(STEP_FREE_RUN_STATE, st);
}

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

/*void rmsnorm(float* o, float* x, float* weight, int size) {
    // calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    // normalize and scale
    for (int j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}
*/
void rmsnorm(float* o, const float* x, const float* weight, int size) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
    for (int j = 0; j < size; j += 8) {
        // sum of squares, 2 accumulators
        float32x4_t a = vld1q_f32(x + j), b = vld1q_f32(x + j + 4);
        s0 = vfmaq_f32(s0, a, a);
        s1 = vfmaq_f32(s1, b, b);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1)) / size + 1e-5f;
    ss = 1.0f / __builtin_sqrtf(ss);
    // = sqrtf
    for (int j = 0; j < size; j += 4) {
        // normalize and scale
        float32x4_t v = vmulq_n_f32(vld1q_f32(x + j), ss);
        vst1q_f32(o + j, vmulq_f32(vld1q_f32(weight + j), v));
    }
}

/*void softmax(float* x, int size) {
    // find max value (for numerical stability)
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    // exp and sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    // normalize
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}
*/

void softmax(float* x, int size) {
    int i = 0;
    float32x4_t m = vdupq_n_f32(x[0]);
    for (; i + 4 <= size; i += 4) m = vmaxq_f32(m, vld1q_f32(x + i));
    float max_val = vmaxvq_f32(m); // max of the 4 lanes
    for (; i < size; i++) if (x[i] > max_val) max_val = x[i];//    tail
    float sum = 0.0f;
    for (i = 0; i < size; i++) { // no NEON exp instruction: scalar
        x[i] = __builtin_expf(x[i] - max_val); // = expf
        sum += x[i];
    }
    float inv = 1.0f / sum; // one divide, then multiplies
    float32x4_t vinv = vdupq_n_f32(inv);
    for (i = 0; i + 4 <= size; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < size; i++) x[i] *= inv;
}

void matmul(float* xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // inputs to this function are both int8 quantized in groups of GS
    const uint8_t *wq = (const uint8_t *)w->q;
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        int in = i * n;

        for (int j = 0; j <= n - GS; j += GS) {
            int32_t ival = 0;
#if defined(__ARM_FEATURE_DOTPROD)
            int32x4_t acc = vdupq_n_s32(0);
            uint8x16_t mask = vdupq_n_u8(0x0F);
            int8x16_t  bias = vdupq_n_s8(8);
            int k = 0;
            for (; k <= GS - 32; k += 32) {
                uint8x16_t packed = vld1q_u8(wq + (in + j + k) / 2); // 16 bytes = 32 4-bit weights
                int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), bias);
                int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);

                int8x16x2_t vx = vld2q_s8(x->q + j + k); // val[0] = even x, val[1] = odd x
                acc = vdotq_s32(acc, vx.val[0], w_lo);
                acc = vdotq_s32(acc, vx.val[1], w_hi);
            }
            ival = vaddvq_s32(acc);
            for (; k < GS; k += 2) {
                uint8_t byte = wq[(in + j + k) / 2];
                int32_t lo = (int32_t)(byte & 0x0F) - 8;
                int32_t hi = (int32_t)(byte >> 4) - 8;
                ival += ((int32_t)x->q[j + k])     * lo;
                ival += ((int32_t)x->q[j + k + 1]) * hi;
            }
#elif defined(__ARM_NEON)
            int32x4_t acc = vdupq_n_s32(0);
            uint8x16_t mask = vdupq_n_u8(0x0F);
            int8x16_t  bias = vdupq_n_s8(8);
            int k = 0;
            for (; k <= GS - 32; k += 32) {
                uint8x16_t packed = vld1q_u8(wq + (in + j + k) / 2);
                int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), bias);
                int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias);

                int8x16x2_t vx = vld2q_s8(x->q + j + k);
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(vx.val[0]),  vget_low_s8(w_lo)));
                acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(vx.val[0]), vget_high_s8(w_lo)));
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(vx.val[1]),  vget_low_s8(w_hi)));
                acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(vx.val[1]), vget_high_s8(w_hi)));
            }
            ival = vaddvq_s32(acc);
            for (; k < GS; k += 2) {
                uint8_t byte = wq[(in + j + k) / 2];
                int32_t lo = (int32_t)(byte & 0x0F) - 8;
                int32_t hi = (int32_t)(byte >> 4) - 8;
                ival += ((int32_t)x->q[j + k])     * lo;
                ival += ((int32_t)x->q[j + k + 1]) * hi;
            }
#else
            for (int k = 0; k < GS; k += 2) {
                uint8_t byte = wq[(in + j + k) / 2];
                int32_t lo = (int32_t)(byte & 0x0F) - 8;
                int32_t hi = (int32_t)(byte >> 4) - 8;
                ival += ((int32_t)x->q[j + k])     * lo;
                ival += ((int32_t)x->q[j + k + 1]) * hi;
            }
#endif
            val += ((float) ival) * w->s[(in + j) / GS] * x->s[j / GS];
        }

        xout[i] = val;
    }
}

float* forward(Transformer* transformer, int token, int pos) {

    // a few convenience variables
    Config* p = &transformer->config;
    TransformerWeights* w = &transformer->weights;
    RunState* s = &transformer->state;
    float *x = s->x;
    int dim = p->dim;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
    int hidden_dim =  p->hidden_dim;
    int head_size = dim / p->n_heads;

    // copy the token embedding into x
    StepTimer st = step_begin();
    memcpy(x, w->token_embedding_table + token*dim, dim * sizeof(float));
    step_end(STEP_TOKEN_EMBEDDING, st);

    // forward all the layers
    for (int l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        st = step_begin();
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);
        step_end(STEP_ATT_RMSNORM, st);

        // qkv matmuls for this position
        st = step_begin();
        quantize(&s->xq, s->xb, dim);
        step_end(STEP_QUANTIZE, st);

        st = step_begin();
        matmul(s->q, &s->xq, w->wq + l, dim, dim);
        step_end(STEP_Q_MATMUL, st);

        st = step_begin();
        matmul(s->k, &s->xq, w->wk + l, dim, kv_dim);
        step_end(STEP_K_MATMUL, st);

        st = step_begin();
        matmul(s->v, &s->xq, w->wv + l, dim, kv_dim);
        step_end(STEP_V_MATMUL, st);

        // RoPE relative positional encoding: complex-valued rotate q and k in each head
        st = step_begin();
        for (int i = 0; i < dim; i+=2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(10000.0f, head_dim / (float)head_size);
            float val = pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);
            int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
            for (int v = 0; v < rotn; v++) {
                float* vec = v == 0 ? s->q : s->k;
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }
        step_end(STEP_ROPE, st);

        // save key,value at this time step (pos) to our kv cache
        int loff = l * p->seq_len * kv_dim;
        float* key_cache_row = s->key_cache + loff + pos * kv_dim;
        float* value_cache_row = s->value_cache + loff + pos * kv_dim;
        memcpy(key_cache_row, s->k, kv_dim * sizeof(*key_cache_row));
        memcpy(value_cache_row, s->v, kv_dim * sizeof(*value_cache_row));

        // multihead attention. iterate over all heads
        st = step_begin();
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            float* q = s->q + h * head_size;
            float* att = s->att + h * p->seq_len;
            for (int t = 0; t <= pos; t++) {
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                att[t] = score;
            }

            softmax(att, pos + 1);

            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
        step_end(STEP_MULTIHEAD_ATT, st);

        // final matmul to get the output of the attention
        st = step_begin();
        quantize(&s->xq, s->xb, dim);
        step_end(STEP_QUANTIZE, st);

        st = step_begin();
        matmul(s->xb2, &s->xq, w->wo + l, dim, dim);
        step_end(STEP_ATT_OUT_MATMUL, st);

        // residual connection back into x
        st = step_begin();
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb2[i];
        }
        step_end(STEP_ATT_RESIDUAL, st);

        // ffn rmsnorm
        st = step_begin();
        rmsnorm(s->xb, x, w->rms_ffn_weight + l*dim, dim);
        step_end(STEP_FFN_RMSNORM, st);

        // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
        st = step_begin();
        quantize(&s->xq, s->xb, dim);
        step_end(STEP_QUANTIZE, st);

        st = step_begin();
        matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim);
        step_end(STEP_FFN_W1_MATMUL, st);

        st = step_begin();
        matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim);
        step_end(STEP_FFN_W3_MATMUL, st);

        // SwiGLU non-linearity
        st = step_begin();
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val *= (1.0f / (1.0f + expf(-val)));
            val *= s->hb2[i];
            s->hb[i] = val;
        }
        step_end(STEP_FFN_SWIGLU, st);

        // final matmul to get the output of the ffn
        st = step_begin();
        quantize(&s->hq, s->hb, hidden_dim);
        step_end(STEP_QUANTIZE, st);

        st = step_begin();
        matmul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);
        step_end(STEP_FFN_W2_MATMUL, st);

        // residual connection
        st = step_begin();
        for (int i = 0; i < dim; i++) {
            x[i] += s->xb[i];
        }
        step_end(STEP_FFN_RESIDUAL, st);
    }

    // final rmsnorm
    st = step_begin();
    rmsnorm(x, x, w->rms_final_weight, dim);
    step_end(STEP_FINAL_RMSNORM, st);

    // classifier into logits
    st = step_begin();
    quantize(&s->xq, x, dim);
    step_end(STEP_QUANTIZE, st);

    st = step_begin();
    matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
    step_end(STEP_CLASSIFIER_MATMUL, st);
    return s->logits;
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
    char *str;
    int id;
} TokenIndex;

typedef struct {
    char** vocab;
    float* vocab_scores;
    TokenIndex *sorted_vocab;
    int vocab_size;
    unsigned int max_token_length;
    unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
    return strcmp(((TokenIndex*)a)->str, ((TokenIndex*)b)->str);
}

void build_tokenizer(Tokenizer* t, char* tokenizer_path, int vocab_size) {
    t->vocab_size = vocab_size;
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0';
    }
    fclose(file);
}

void free_tokenizer(Tokenizer* t) {
    for (int i = 0; i < t->vocab_size; i++) { free(t->vocab[i]); }
    free(t->vocab);
    free(t->vocab_scores);
    free(t->sorted_vocab);
}

char* decode(Tokenizer* t, int prev_token, int token) {
    char *piece = t->vocab[token];
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return;
        }
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    TokenIndex tok = { .str = str };
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        StepTimer st_sort = step_begin();
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
        step_end(STEP_ENCODE_SORT_VOCAB, st_sort);
    }

    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;

    *n_tokens = 0;
    if (bos) tokens[(*n_tokens)++] = 1;

    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    StepTimer st_utf8 = step_begin();
    for (char *c = text; *c != '\0'; c++) {
        if ((*c & 0xC0) != 0x80) {
            str_len = 0;
        }
        str_buffer[str_len++] = *c;
        str_buffer[str_len] = '\0';

        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            for (size_t i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0;
    }
    step_end(STEP_ENCODE_UTF8, st_utf8);

    StepTimer st_merge = step_begin();
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break;
        }

        tokens[best_idx] = best_id;
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--;
    }
    step_end(STEP_ENCODE_BPE_MERGE, st_merge);

    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token

typedef struct {
    float prob;
    int index;
} ProbIndex;

typedef struct {
    int vocab_size;
    ProbIndex* probindex;
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float* probabilities, int n) {
    int max_i = 0;
    float max_p = probabilities[0];
    for (int i = 1; i < n; i++) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_mult(float* probabilities, int n, float coin) {
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1;
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    int n0 = 0;
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1;
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break;
        }
    }

    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index;
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) {
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    int next;
    if (sampler->temperature == 0.0f) {
        StepTimer st = step_begin();
        next = sample_argmax(logits, sampler->vocab_size);
        step_end(STEP_SAMPLE_ARGMAX, st);
    } else {
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        StepTimer st = step_begin();
        softmax(logits, sampler->vocab_size);
        step_end(STEP_SAMPLE_SOFTMAX, st);
        float coin = random_f32(&sampler->rng_state);
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            st = step_begin();
            next = sample_mult(logits, sampler->vocab_size, coin);
            step_end(STEP_SAMPLE_MULT, st);
        } else {
            st = step_begin();
            next = sample_topp(logits, sampler->vocab_size, sampler->topp, sampler->probindex, coin);
            step_end(STEP_SAMPLE_TOPP, st);
        }
    }
    return next;
}

// ----------------------------------------------------------------------------
// generation loop

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler, char *prompt, int steps) {
    char *empty_prompt = "";
    if (prompt == NULL) { prompt = empty_prompt; }

    double infer_start_us = time_in_us();

    // encode the (string) prompt into tokens sequence
    StepTimer st = step_begin();
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int));
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    step_end(STEP_ENCODE, st);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    double first_token_us = 0.0;
    int output_tokens = 0;
    int next;
    int token = prompt_tokens[0];
    int* token_store = (int*)malloc(steps * sizeof(int));
    int pos = 0;
    while (pos < steps) {
        token_store[pos] = token;
        // forward the transformer to get logits for the next token
        st = step_begin();
        float* logits = forward(transformer, token, pos);
        step_end(STEP_FORWARD, st);

        // advance the state machine
        if (pos < num_prompt_tokens - 1) {
            next = prompt_tokens[pos + 1];
        } else {
            st = step_begin();
            next = sample(sampler, logits);
            step_end(STEP_SAMPLE, st);
            if (output_tokens == 0) {
                first_token_us = time_in_us();
            }
            output_tokens++;
        }
        pos++;

        // data-dependent terminating condition: the BOS (=1) token delimits sequences
        if (next == 1) { break; }

        // print the token as string, decode it with the Tokenizer object
        st = step_begin();
        char* piece = decode(tokenizer, token, next);
        step_end(STEP_DECODE, st);
        safe_printf(piece);
        fflush(stdout);
        token = next;
    }
    printf("\n");

    double infer_end_us = time_in_us();
    g_model_metrics.prompt_tokens = num_prompt_tokens;
    g_model_metrics.output_tokens = output_tokens;
    g_model_metrics.total_us = infer_end_us - infer_start_us;
    if (output_tokens >= 1) {
        g_model_metrics.ttft_us = first_token_us - infer_start_us;
    }
    if (output_tokens > 1) {
        g_model_metrics.decode_us = infer_end_us - first_token_us;
        double tok_s = (double)(output_tokens - 1) / (g_model_metrics.decode_us / 1e6);
        double tpot_ms = (g_model_metrics.decode_us / 1000.0) / (double)(output_tokens - 1);
        fprintf(stderr, "achieved tok/s: %.2f | TTFT: %.3f ms | TPOT: %.3f ms/tok\n",
                tok_s, g_model_metrics.ttft_us / 1000.0, tpot_ms);
    } else if (output_tokens == 1) {
        fprintf(stderr, "TTFT: %.3f ms\n", g_model_metrics.ttft_us / 1000.0);
    }
    if (g_profile_fp) {
        fprintf(g_profile_fp, "=== GENERATED TOKEN IDS (%d) ===\n", pos);
        for (int i = 0; i < pos; i++) {
            fprintf(g_profile_fp, "%d%s", token_store[i], (i + 1 < pos) ? " " : "\n");
        }
        fprintf(g_profile_fp, "\n");
    }
    free(token_store);
    free(prompt_tokens);
}

void read_stdin(const char* guide, char* buffer, size_t bufsize) {
    printf("%s", guide);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') {
            buffer[len - 1] = '\0';
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc(1152 * sizeof(int));
    int user_idx = 0;

    int8_t user_turn = 1;
    int next = 0;
    int token;
    int pos = 0;

    double turn_start_us = 0.0;
    double first_token_us = 0.0;
    int turn_output_tokens = 0;

    while (pos < steps) {
        if (user_turn) {
            if (turn_output_tokens > 1) {
                g_model_metrics.decode_us += (time_in_us() - first_token_us);
            }
            if (pos == 0) {
                if (cli_system_prompt == NULL) {
                    read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt));
                } else {
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            if (pos == 0 && cli_user_prompt != NULL) {
                strcpy(user_prompt, cli_user_prompt);
            } else {
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }
            if (pos == 0 && system_prompt[0] != '\0') {
                char system_template[] = "[INST] <<SYS>>\n%s\n<</SYS>>\n\n%s [/INST]";
                sprintf(rendered_prompt, system_template, system_prompt, user_prompt);
            } else {
                char user_template[] = "[INST] %s [/INST]";
                sprintf(rendered_prompt, user_template, user_prompt);
            }
            turn_start_us = time_in_us();
            turn_output_tokens = 0;

            StepTimer st_enc = step_begin();
            encode(tokenizer, rendered_prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
            step_end(STEP_ENCODE, st_enc);
            g_model_metrics.prompt_tokens += num_prompt_tokens;

            user_idx = 0;
            user_turn = 0;
            printf("Assistant: ");
        }

        if (user_idx < num_prompt_tokens) {
            token = prompt_tokens[user_idx++];
        } else {
            token = next;
        }
        if (token == 2) { user_turn = 1; }

        StepTimer st = step_begin();
        float* logits = forward(transformer, token, pos);
        step_end(STEP_FORWARD, st);

        st = step_begin();
        next = sample(sampler, logits);
        step_end(STEP_SAMPLE, st);
        pos++;

        if (user_idx >= num_prompt_tokens && next != 2) {
            if (turn_output_tokens == 0) {
                first_token_us = time_in_us();
                if (g_model_metrics.output_tokens == 0) {
                    g_model_metrics.ttft_us = first_token_us - turn_start_us;
                }
            }
            turn_output_tokens++;
            g_model_metrics.output_tokens++;

            st = step_begin();
            char* piece = decode(tokenizer, token, next);
            step_end(STEP_DECODE, st);
            safe_printf(piece);
            fflush(stdout);
        }
        if (next == 2) { printf("\n"); }
    }
    double chat_end_us = time_in_us();
    if (turn_output_tokens > 1) {
        g_model_metrics.decode_us += (chat_end_us - first_token_us);
    }
    if (turn_start_us > 0.0) {
        g_model_metrics.total_us = chat_end_us - turn_start_us;
    }
    printf("\n");
    free(prompt_tokens);
}

// ----------------------------------------------------------------------------
// CLI, include only if not testing
#ifndef TESTING

void error_usage() {
    fprintf(stderr, "Usage:   runq <checkpoint> [options]\n");
    fprintf(stderr, "Example: runq model_q80.bin -n 256 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: generate\n");
    fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
    fprintf(stderr, "  -l <string> profile log file path, default: profile_q80.log\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {

    // default parameters
    char *checkpoint_path = NULL;
    char *tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;
    float topp = 0.9f;
    int steps = 256;
    char *prompt = NULL;
    unsigned long long rng_seed = 0;
    char *mode = "generate";
    char *system_prompt = NULL;
    char *profile_log_path = "profile_q80.log";

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        if (i + 1 >= argc) { error_usage(); }
        if (argv[i][0] != '-') { error_usage(); }
        if (strlen(argv[i]) != 2) { error_usage(); }
        if (argv[i][1] == 't') { temperature = atof(argv[i + 1]); }
        else if (argv[i][1] == 'p') { topp = atof(argv[i + 1]); }
        else if (argv[i][1] == 's') { rng_seed = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'n') { steps = atoi(argv[i + 1]); }
        else if (argv[i][1] == 'i') { prompt = argv[i + 1]; }
        else if (argv[i][1] == 'z') { tokenizer_path = argv[i + 1]; }
        else if (argv[i][1] == 'm') { mode = argv[i + 1]; }
        else if (argv[i][1] == 'y') { system_prompt = argv[i + 1]; }
        else if (argv[i][1] == 'l') { profile_log_path = argv[i + 1]; }
        else { error_usage(); }
    }

    // parameter validation/overrides
    if (rng_seed <= 0) rng_seed = (unsigned int)time(NULL);
    if (temperature < 0.0) temperature = 0.0;
    if (topp < 0.0 || 1.0 < topp) topp = 0.9;
    if (steps < 0) steps = 0;

    // initialize profiling log file (default: profile_q80.log)
    profile_init(profile_log_path);

    // build the Transformer via the model .bin file
    Transformer transformer;
    StepTimer st = step_begin();
    build_transformer(&transformer, checkpoint_path);

    // Uncomment to dump teacher-forced logits for Q8_0 numerical error testing:
    
    /*FILE *fp = fopen("logits_q80.bin", "wb");
    FILE *rtf = fopen("reference_tokens_euro.txt", "r");
    if (fp && rtf) {
        int token, pos = 0;
        while (fscanf(rtf, "%d", &token) == 1) {
            float *logits = forward(&transformer, token, pos);
            fwrite(logits, sizeof(float), transformer.config.vocab_size, fp);
            pos++;
        }
        fclose(fp);
        fclose(rtf);
        fprintf(stderr, "Wrote Q8_0 logits for %d tokens to logits_q80.bin\n", pos);
    }*/
    
    step_end(STEP_BUILD_TRANSFORMER, st);
    if (steps == 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;

    // build the Tokenizer via the tokenizer .bin file
    Tokenizer tokenizer;
    st = step_begin();
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);
    step_end(STEP_BUILD_TOKENIZER, st);

    // build the Sampler
    Sampler sampler;
    st = step_begin();
    build_sampler(&sampler, transformer.config.vocab_size, temperature, topp, rng_seed);
    step_end(STEP_BUILD_SAMPLER, st);

    // run!
    st = step_begin();
    if (strcmp(mode, "generate") == 0) {
        generate(&transformer, &tokenizer, &sampler, prompt, steps);
        step_end(STEP_GENERATE_OR_CHAT, st);
    } else if (strcmp(mode, "chat") == 0) {
        chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
        step_end(STEP_GENERATE_OR_CHAT, st);
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        profile_close();
        error_usage();
    }

    // memory and file handles cleanup
    st = step_begin();
    free_sampler(&sampler);
    step_end(STEP_FREE_SAMPLER, st);

    st = step_begin();
    free_tokenizer(&tokenizer);
    step_end(STEP_FREE_TOKENIZER, st);

    st = step_begin();
    free_transformer(&transformer);
    step_end(STEP_FREE_TRANSFORMER, st);

    // write summary report and close profile log
    profile_close();
    return 0;
}
#endif
