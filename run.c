/* Inference for Llama-2 Transformer model in pure C */

#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <ctype.h>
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
    
#endif

#ifdef _OPENMP
    #include <omp.h>
#endif
#if defined(__ARM_NEON)
    #include <arm_neon.h>
#endif

// ----------------------------------------------------------------------------
// Profiling utilities: speed, memory, and LLM generation metrics (summary only)

typedef enum {
    STEP_READ_CHECKPOINT,
    STEP_MEMORY_MAP_WEIGHTS,
    STEP_MALLOC_RUN_STATE,
    STEP_BUILD_TRANSFORMER,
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
static const char *g_profile_path = "profile.log";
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
    // token embedding table
    float* token_embedding_table;    // (vocab_size, dim)
    // weights for rmsnorms
    float* rms_att_weight; // (layer, dim) rmsnorm weights
    float* rms_ffn_weight; // (layer, dim)
    // weights for matmuls. note dim == n_heads * head_size
    float* wq; // (layer, dim, n_heads * head_size)
    float* wk; // (layer, dim, n_kv_heads * head_size)
    float* wv; // (layer, dim, n_kv_heads * head_size)
    float* wo; // (layer, n_heads * head_size, dim)
    // weights for ffn
    float* w1; // (layer, hidden_dim, dim)
    float* w2; // (layer, dim, hidden_dim)
    float* w3; // (layer, hidden_dim, dim)
    // final rmsnorm
    float* rms_final_weight; // (dim,)
    // (optional) classifier weights for the logits, on the last layer
    float* wcls;
} TransformerWeights;

typedef struct {
    // current wave of activations
    float *x; // activation at current time stamp (dim,)
    float *xb; // same, but inside a residual branch (dim,)
    float *xb2; // an additional buffer just for convenience (dim,)
    float *hb; // buffer for hidden dimension in the ffn (hidden_dim,)
    float *hb2; // buffer for hidden dimension in the ffn (hidden_dim,)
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
    s->q = calloc(p->dim, sizeof(float));
    s->key_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->value_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
    s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
    s->logits = calloc(p->vocab_size, sizeof(float));
    // ensure all mallocs went fine
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q
     || !s->key_cache || !s->value_cache || !s->att || !s->logits) {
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
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

void memory_map_weights(TransformerWeights *w, Config* p, float* ptr, int shared_weights) {
    int head_size = p->dim / p->n_heads;
    // make sure the multiplications below are done in 64bit to fit the parameter counts of 13B+ models
    unsigned long long n_layers = p->n_layers;
    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * p->dim;
    w->wq = ptr;
    ptr += n_layers * p->dim * (p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * p->dim * (p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (p->n_heads * head_size) * p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * p->dim;
    w->w1 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * p->hidden_dim * p->dim;
    w->w3 = ptr;
    ptr += n_layers * p->dim * p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += p->dim;
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_real (for RoPE)
    ptr += p->seq_len * head_size / 2; // skip what used to be freq_cis_imag (for RoPE)
    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

void read_checkpoint(char* checkpoint, Config* config, TransformerWeights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE *file = fopen(checkpoint, "rb");
    if (!file) { fprintf(stderr, "Couldn't open file %s\n", checkpoint); exit(EXIT_FAILURE); }
    // read in the config header
    if (fread(config, sizeof(Config), 1, file) != 1) { exit(EXIT_FAILURE); }
    // negative vocab size is hacky way of signaling unshared weights. bit yikes.
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);
    // figure out the file size
    fseek(file, 0, SEEK_END); // move file pointer to end of file
    *file_size = ftell(file); // get the file size, in bytes
    fclose(file);
    // memory map the Transformer weights into the data pointer
    *fd = open(checkpoint, O_RDONLY); // open in read only mode
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    float* weights_ptr = *data + sizeof(Config)/sizeof(float);
    StepTimer st = step_begin();
    memory_map_weights(weights, config, weights_ptr, shared_weights);
    step_end(STEP_MEMORY_MAP_WEIGHTS, st);
}

void build_transformer(Transformer *t, char* checkpoint_path) {
    // read in the Config and the Weights from the checkpoint
    StepTimer st = step_begin();
    read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data, &t->file_size);
    step_end(STEP_READ_CHECKPOINT, st);
    // allocate the RunState buffers
    st = step_begin();
    malloc_run_state(&t->state, &t->config);
    step_end(STEP_MALLOC_RUN_STATE, st);
}

void free_transformer(Transformer* t) {
    // close the memory mapping
    if (t->data != MAP_FAILED) { munmap(t->data, t->file_size); }
    if (t->fd != -1) { close(t->fd); }
    // free the RunState buffers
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



void matmul(float* xout, float* x, float* w, int n,int d) {
    for (int i = 0; i < d; i++) {
        const float* row = w + (long)i * n;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int j = 0; j < n; j += 16) {
        // 4 vectors = 16   floats per step
            a0 = vfmaq_f32(a0, vld1q_f32(row + j),vld1q_f32(x + j));
            a1 = vfmaq_f32(a1, vld1q_f32(row + j + 4), vld1q_f32(x + j + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(row + j + 8), vld1q_f32(x + j + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(row + j + 12), vld1q_f32(x + j + 12));
        }
        // add the 4 accumulators, then the 4 lanes
        xout[i] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        }
}

/*void matmul(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // by far the most amount of time is spent inside this little function
    int i;
    #pragma omp parallel for private(i)
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}
*/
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
    float* content_row = w->token_embedding_table + token * dim;
    memcpy(x, content_row, dim*sizeof(*x));
    step_end(STEP_TOKEN_EMBEDDING, st);

    // forward all the layers
    for(unsigned long long l = 0; l < p->n_layers; l++) {

        // attention rmsnorm
        st = step_begin();
        rmsnorm(s->xb, x, w->rms_att_weight + l*dim, dim);
        step_end(STEP_ATT_RMSNORM, st);

        // key and value point to the kv cache
        int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
        s->k = s->key_cache + loff + pos * kv_dim;
        s->v = s->value_cache + loff + pos * kv_dim;

        // qkv matmuls for this position
        st = step_begin();
        matmul(s->q, s->xb, w->wq + l*dim*dim, dim, dim);
        step_end(STEP_Q_MATMUL, st);

        st = step_begin();
        matmul(s->k, s->xb, w->wk + l*dim*kv_dim, dim, kv_dim);
        step_end(STEP_K_MATMUL, st);

        st = step_begin();
        matmul(s->v, s->xb, w->wv + l*dim*kv_dim, dim, kv_dim);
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
                float* vec = v == 0 ? s->q : s->k; // the vector to rotate (query or key)
                float v0 = vec[i];
                float v1 = vec[i+1];
                vec[i]   = v0 * fcr - v1 * fci;
                vec[i+1] = v0 * fci + v1 * fcr;
            }
        }
        step_end(STEP_ROPE, st);

        // multihead attention. iterate over all heads
        st = step_begin();
        int h;
        #pragma omp parallel for private(h)
        for (h = 0; h < p->n_heads; h++) {
            // get the query vector for this head
            float* q = s->q + h * head_size;
            // attention scores for this head
            float* att = s->att + h * p->seq_len;
            // iterate over all timesteps, including the current one
            for (int t = 0; t <= pos; t++) {
                // get the key vector for this head and at this timestep
                float* k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // calculate the attention score as the dot product of q and k
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    score += q[i] * k[i];
                }
                score /= sqrtf(head_size);
                // save the score to the attention buffer
                att[t] = score;
            }

            // softmax the scores to get attention weights, from 0..pos inclusively
            softmax(att, pos + 1);

            // weighted sum of the values, store back into xb
            float* xb = s->xb + h * head_size;
            memset(xb, 0, head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                // get the value vector for this head and at this timestep
                float* v = s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
                // get the attention weight for this timestep
                float a = att[t];
                // accumulate the weighted value into xb
                for (int i = 0; i < head_size; i++) {
                    xb[i] += a * v[i];
                }
            }
        }
        step_end(STEP_MULTIHEAD_ATT, st);

        // final matmul to get the output of the attention
        st = step_begin();
        matmul(s->xb2, s->xb, w->wo + l*dim*dim, dim, dim);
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
        // first calculate self.w1(x) and self.w3(x)
        st = step_begin();
        matmul(s->hb, s->xb, w->w1 + l*dim*hidden_dim, dim, hidden_dim);
        step_end(STEP_FFN_W1_MATMUL, st);

        st = step_begin();
        matmul(s->hb2, s->xb, w->w3 + l*dim*hidden_dim, dim, hidden_dim);
        step_end(STEP_FFN_W3_MATMUL, st);

        // SwiGLU non-linearity
        st = step_begin();
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
            val *= (1.0f / (1.0f + expf(-val)));
            // elementwise multiply with w3(x)
            val *= s->hb2[i];
            s->hb[i] = val;
        }
        step_end(STEP_FFN_SWIGLU, st);

        // final matmul to get the output of the ffn
        st = step_begin();
        matmul(s->xb, s->hb, w->w2 + l*dim*hidden_dim, hidden_dim, dim);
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
    matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);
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
    // i should have written the vocab_size into the tokenizer file... sigh
    t->vocab_size = vocab_size;
    // malloc space to hold the scores and the strings
    t->vocab = (char**)malloc(vocab_size * sizeof(char*));
    t->vocab_scores = (float*)malloc(vocab_size * sizeof(float));
    t->sorted_vocab = NULL; // initialized lazily
    for (int i = 0; i < 256; i++) {
        t->byte_pieces[i * 2] = (unsigned char)i;
        t->byte_pieces[i * 2 + 1] = '\0';
    }
    // read in the file
    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) { fprintf(stderr, "couldn't load %s\n", tokenizer_path); exit(EXIT_FAILURE); }
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE);}
        if (fread(&len, sizeof(int), 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i] = (char *)malloc(len + 1);
        if (fread(t->vocab[i], len, 1, file) != 1) { fprintf(stderr, "failed read\n"); exit(EXIT_FAILURE); }
        t->vocab[i][len] = '\0'; // add the string terminating token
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
    // following BOS (1) token, sentencepiece decoder strips any leading whitespace (see PR #89)
    if (prev_token == 1 && piece[0] == ' ') { piece++; }
    // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
    // parse this and convert and return the actual byte
    unsigned char byte_val;
    if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
        piece = (char*)t->byte_pieces + byte_val * 2;
    }
    return piece;
}

void safe_printf(char *piece) {
    // piece might be a raw byte token, and we only want to print printable chars or whitespace
    // because some of the other bytes can be various control codes, backspace, etc.
    if (piece == NULL) { return; }
    if (piece[0] == '\0') { return; }
    if (piece[1] == '\0') {
        unsigned char byte_val = piece[0];
        if (!(isprint(byte_val) || isspace(byte_val))) {
            return; // bad byte, don't print it
        }
    }
    printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    TokenIndex tok = { .str = str }; // acts as the key to search for
    TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}

void encode(Tokenizer* t, char *text, int8_t bos, int8_t eos, int *tokens, int *n_tokens) {
    // encode the string text (input) into an upper-bound preallocated tokens[] array
    // bos != 0 means prepend the BOS token (=1), eos != 0 means append the EOS token (=2)
    if (text == NULL) { fprintf(stderr, "cannot encode NULL text\n"); exit(EXIT_FAILURE); }

    if (t->sorted_vocab == NULL) {
        // lazily malloc and sort the vocabulary
        StepTimer st_sort = step_begin();
        t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
        for (int i = 0; i < t->vocab_size; i++) {
            t->sorted_vocab[i].str = t->vocab[i];
            t->sorted_vocab[i].id = i;
        }
        qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
        step_end(STEP_ENCODE_SORT_VOCAB, st_sort);
    }

    // create a temporary buffer that will store merge candidates of always two consecutive tokens
    // *2 for concat, +1 for null terminator +2 for UTF8 (in case max_token_length is 1)
    char* str_buffer = malloc((t->max_token_length*2 +1 +2) * sizeof(char));
    size_t str_len = 0;

    // start at 0 tokens
    *n_tokens = 0;

    // add optional BOS (=1) token, if desired
    if (bos) tokens[(*n_tokens)++] = 1;

    // add_dummy_prefix is true by default
    // so prepend a dummy prefix token to the input string, but only if text != ""
    // TODO: pretty sure this isn't correct in the general case but I don't have the
    // energy to read more of the sentencepiece code to figure out what it's doing
    if (text[0] != '\0') {
        int dummy_prefix = str_lookup(" ", t->sorted_vocab, t->vocab_size);
        tokens[(*n_tokens)++] = dummy_prefix;
    }

    // Okay UTF-8 time. This will get messy. Here is the reference from Wikipedia:
    // Code point ↔ UTF-8 conversion
    // First code point	Last code point	Byte 1	Byte 2	Byte 3	Byte 4
    // U+0000	U+007F	    0xxxxxxx
    // U+0080	U+07FF	    110xxxxx	10xxxxxx
    // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
    // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx	10xxxxxx

    // process the raw (UTF-8) byte sequence of the input string
    StepTimer st_utf8 = step_begin();
    for (char *c = text; *c != '\0'; c++) {

        // reset buffer if the current byte is ASCII or a leading byte
        // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros the rest
        // 0x80 is 10000000
        // in UTF-8, all continuation bytes start with "10" in first two bits
        // so in English this is: "if this byte is not a continuation byte"
        if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
        }

        // append the current byte to the buffer
        str_buffer[str_len++] = *c; // ++ is post-increment, incremented after this line
        str_buffer[str_len] = '\0';

        // while the next character is a continuation byte, continue appending
        // but if there are too many of them, just stop to avoid overruning str_buffer size.
        if ((*(c+1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
        }

        // ok c+1 is not a continuation byte, so we've read in a full codepoint
        int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

        if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            tokens[(*n_tokens)++] = id;
        } else {
            // byte_fallback encoding: just encode each byte as a token
            // +3 is here because the first 3 vocab elements are <unk>, <s>, </s>
            // so the individual bytes only start at index 3
            for (int i=0; i < str_len; i++) {
                tokens[(*n_tokens)++] = (unsigned char)str_buffer[i] + 3;
            }
        }
        str_len = 0; // protect against a sequence of stray UTF8 continuation bytes
    }
    step_end(STEP_ENCODE_UTF8, st_utf8);

    // merge the best consecutive pair each iteration, according the scores in vocab_scores
    StepTimer st_merge = step_begin();
    while (1) {
        float best_score = -1e10;
        int best_id = -1;
        int best_idx = -1;

        for (int i=0; i < (*n_tokens-1); i++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[tokens[i]], t->vocab[tokens[i+1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                // this merge pair exists in vocab! record its score and position
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
        }

        // merge the consecutive pair (best_idx, best_idx+1) into new token best_id
        tokens[best_idx] = best_id;
        // delete token at position best_idx+1, shift the entire sequence back 1
        for (int i = best_idx+1; i < (*n_tokens-1); i++) {
            tokens[i] = tokens[i+1];
        }
        (*n_tokens)--; // token length decreased
    }
    step_end(STEP_ENCODE_BPE_MERGE, st_merge);

    // add optional EOS (=2) token, if desired
    if (eos) tokens[(*n_tokens)++] = 2;

    free(str_buffer);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
    float prob;
    int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
    int vocab_size;
    ProbIndex* probindex; // buffer used in top-p sampling
    float temperature;
    float topp;
    unsigned long long rng_state;
} Sampler;

int sample_argmax(float* probabilities, int n) {
    // return the index that has the highest probability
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
    // sample index from probabilities (they must sum to 1!)
    // coin is a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

int compare(const void* a, const void* b) {
    ProbIndex* a_ = (ProbIndex*) a;
    ProbIndex* b_ = (ProbIndex*) b;
    if (a_->prob > b_->prob) return -1;
    if (a_->prob < b_->prob) return 1;
    return 0;
}

int sample_topp(float* probabilities, int n, float topp, ProbIndex* probindex, float coin) {
    // top-p sampling (or "nucleus sampling") samples from the smallest set of
    // tokens that exceed probability topp. This way we never sample tokens that
    // have very low probabilities and are less likely to go "off the rails".
    // coin is a random number in [0, 1), usually from random_f32()

    int n0 = 0;
    // quicksort indices in descending order of probabilities
    // values smaller than (1 - topp) / (n - 1) cannot be part of the result
    // so for efficiency we crop these out as candidates before sorting
    const float cutoff = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }
    qsort(probindex, n0, sizeof(ProbIndex), compare);

    // truncate the list where cumulative probability exceeds topp
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1; // in case of rounding errors consider all elements
    for (int i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break; // we've exceeded topp by including last_idx
        }
    }

    // sample from the truncated list
    float r = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            return probindex[i].index;
        }
    }
    return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler* sampler, int vocab_size, float temperature, float topp, unsigned long long rng_seed) {
    sampler->vocab_size = vocab_size;
    sampler->temperature = temperature;
    sampler->topp = topp;
    sampler->rng_state = rng_seed;
    // buffer only used with nucleus sampling; may not need but it's ~small
    sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler* sampler) {
    free(sampler->probindex);
}

unsigned int random_u32(unsigned long long *state) {
    // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler* sampler, float* logits) {
    // sample the token given the logits and some hyperparameters
    int next;
    if (sampler->temperature == 0.0f) {
        // greedy argmax sampling: take the token with the highest probability
        StepTimer st = step_begin();
        next = sample_argmax(logits, sampler->vocab_size);
        step_end(STEP_SAMPLE_ARGMAX, st);
    } else {
        // apply the temperature to the logits
        for (int q=0; q<sampler->vocab_size; q++) { logits[q] /= sampler->temperature; }
        // apply softmax to the logits to get the probabilities for next token
        StepTimer st = step_begin();
        softmax(logits, sampler->vocab_size);
        step_end(STEP_SAMPLE_SOFTMAX, st);
        // flip a (float) coin (this is our source of entropy for sampling)
        float coin = random_f32(&sampler->rng_state);
        // we sample from this distribution to get the next token
        if (sampler->topp <= 0 || sampler->topp >= 1) {
            // simply sample from the predicted probability distribution
            st = step_begin();
            next = sample_mult(logits, sampler->vocab_size, coin);
            step_end(STEP_SAMPLE_MULT, st);
        } else {
            // top-p (nucleus) sampling, clamping the least likely tokens to zero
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
    int* prompt_tokens = (int*)malloc((strlen(prompt)+3) * sizeof(int)); // +3 for '\0', ?BOS, ?EOS
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
    step_end(STEP_ENCODE, st);
    if (num_prompt_tokens < 1) {
        fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
        exit(EXIT_FAILURE);
    }

    // start the main loop
    double first_token_us = 0.0;
    int output_tokens = 0;
    int next;        // will store the next token in the sequence
    int token = prompt_tokens[0]; // kick off with the first token in the prompt
    int* token_store = (int*)malloc(steps * sizeof(int));
    int pos = 0;     // position in the sequence
    while (pos < steps) {
        token_store[pos] = token;
        // forward the transformer to get logits for the next token
        st = step_begin();
        float* logits = forward(transformer, token, pos);
        step_end(STEP_FORWARD, st);
        
        // advance the state machine
        if (pos < num_prompt_tokens - 1) {
            // if we are still processing the input prompt, force the next prompt token
            next = prompt_tokens[pos + 1];
        } else {
            // otherwise sample the next token from the logits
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
        safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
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
    fprintf(g_profile_fp, "=== GENERATED TOKEN IDS (%d) ===\n", steps);
    for (int i = 0; i < steps; i++) {
        fprintf(g_profile_fp, "%d%s", token_store[i], (i + 1 < steps) ? " " : "\n");
        }
    fprintf(g_profile_fp, "\n");
    }   
    free(token_store);
    free(prompt_tokens);
    
}

void read_stdin(const char* guide, char* buffer, size_t bufsize) {
    // read a line from stdin, up to but not including \n
    printf("%s", guide);
    if (fgets(buffer, bufsize, stdin) != NULL) {
        size_t len = strlen(buffer);
        if (len > 0 && buffer[len - 1] == '\n') {
            buffer[len - 1] = '\0'; // strip newline
        }
    }
}

// ----------------------------------------------------------------------------
// chat loop
// I manually inspected the tokens for a few chat conversations compared to
// python reference and that seemed ok, but this was not thoroughly tested and
// is not safely implemented, it's more a proof of concept atm.

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

    // buffers for reading the system prompt and user prompt from stdin
    // you'll notice they are soomewhat haphazardly and unsafely set atm
    char system_prompt[512];
    char user_prompt[512];
    char rendered_prompt[1152];
    int num_prompt_tokens = 0;
    int* prompt_tokens = (int*)malloc(1152 * sizeof(int));
    int user_idx;

    // start the main loop
    int8_t user_turn = 1; // user starts
    int next = 0;         // will store the next token in the sequence
    int token;            // stores the current token to feed into the transformer
    int pos = 0;          // position in the sequence

    double turn_start_us = 0.0;
    double first_token_us = 0.0;
    int turn_output_tokens = 0;

    while (pos < steps) {

        // when it is the user's turn to contribute tokens to the dialog...
        if (user_turn) {
            if (turn_output_tokens > 1) {
                g_model_metrics.decode_us += (time_in_us() - first_token_us);
            }
            if (pos == 0) {
                // at position 0, the user can also contribute a system prompt
                if (cli_system_prompt == NULL) {
                    // system prompt was not passed in, attempt to get it from stdin
                    read_stdin("Enter system prompt (optional): ", system_prompt, sizeof(system_prompt));
                } else {
                    // system prompt was passed in, use it
                    strcpy(system_prompt, cli_system_prompt);
                }
            }
            // get the user prompt
            if (pos == 0 && cli_user_prompt != NULL) {
                // user prompt for position 0 was passed in, use it
                strcpy(user_prompt, cli_user_prompt);
            } else {
                // otherwise get user prompt from stdin
                read_stdin("User: ", user_prompt, sizeof(user_prompt));
            }
            // render user/system prompts into the Llama 2 Chat schema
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

        // determine the token to pass into the transformer next
        if (user_idx < num_prompt_tokens) {
            // if we are still processing the input prompt, force the next prompt token
            token = prompt_tokens[user_idx++];
        } else {
            // otherwise use the next token sampled from previous turn
            token = next;
        }
        // EOS (=2) token ends the Assistant turn
        if (token == 2) { user_turn = 1; }

        // forward the transformer to get logits for the next token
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
    fprintf(stderr, "Usage:   run <checkpoint> [options]\n");
    fprintf(stderr, "Example: run model.bin -n 256 -i \"Once upon a time\"\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
    fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] default 0.9\n");
    fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
    fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = max_seq_len\n");
    fprintf(stderr, "  -i <string> input prompt\n");
    fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
    fprintf(stderr, "  -m <string> mode: generate|chat, default: generate\n");
    fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
    fprintf(stderr, "  -l <string> profile log file path, default: profile.log\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {
	
    // default parameters
    char *checkpoint_path = NULL;  // e.g. out/model.bin
    char *tokenizer_path = "tokenizer.bin";
    float temperature = 1.0f;   // 0.0 = greedy deterministic. 1.0 = original. don't set higher
    float topp = 0.9f;          // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
    int steps = 256;            // number of steps to run for
    char *prompt = NULL;        // prompt string
    unsigned long long rng_seed = 0; // seed rng with time by default
    char *mode = "generate";    // generate|chat
    char *system_prompt = NULL; // the (optional) system prompt to use in chat mode
    char *profile_log_path = "profile.log"; // default profiling log file

    // poor man's C argparse so we can override the defaults above from the command line
    if (argc >= 2) { checkpoint_path = argv[1]; } else { error_usage(); }
    for (int i = 2; i < argc; i+=2) {
        // do some basic validation
        if (i + 1 >= argc) { error_usage(); } // must have arg after flag
        if (argv[i][0] != '-') { error_usage(); } // must start with dash
        if (strlen(argv[i]) != 2) { error_usage(); } // must be -x (one dash, one letter)
        // read in the args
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

    // initialize profiling log file (default: profile.log)
    profile_init(profile_log_path);

    // build the Transformer via the model .bin file
    Transformer transformer;
    StepTimer st = step_begin();
    build_transformer(&transformer, checkpoint_path);
	
	
	/*//getting logit.bins for euro comparison
	FILE *fp = fopen("logits_euro_fp32.bin", "wb");
	FILE *rtf = fopen("reference_tokens_euro.txt", "r");
	int token, pos =0;
	
	while (fscanf(rtf, "%d", &token) == 1){
		float *logits = forward(&transformer, token, pos);
		fwrite(logits, sizeof(float), transformer.config.vocab_size, fp);
		pos++;
	}
	fclose(fp);
	fclose(rtf);
	*/
	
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
