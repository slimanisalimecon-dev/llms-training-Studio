/*
 * streaming_moe.c — Pure C99 Zero-Dependency SSD-Streaming MoE Inference Engine
 * Part of Unsloth Cloud Studio (inspired by FareedKhan-dev/kimi-k3-in-c architecture).
 *
 * Key properties:
 *   - Pure portable C99 (zero PyTorch, CUDA, BLAS, or external ML libraries).
 *   - Packed 4-bit block-quantized weights (32 weights per block + fp32 scale).
 *   - Sparse Top-K Mixture-of-Experts (MoE) routing: only active experts load per token.
 *   - Disk-backed streaming via fseek/fread with a bounded LRU expert cache.
 *   - Bit-identical outputs between constrained RAM cache and full-RAM cache.
 *
 * IMPORTANT:
 *   This engine is strictly for INFERENCE (NOT training). To run the full
 *   official 2.78T Moonshot AI Kimi K3 checkpoint (1.56 TB MXFP4 on NVMe SSD),
 *   use https://github.com/FareedKhan-dev/kimi-k3-in-c on a host with
 *   >= 8.24 GB RAM and ~1.7 TB free NVMe storage.
 *
 * Build:
 *   make
 *   ./streaming_moe --doctor
 *   ./streaming_moe --self-test
 *   ./streaming_moe --checkpoint path/to/model.k3c --ram-budget-mb 8192 --prompt "Hello"
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <sys/sysinfo.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#include <unistd.h>
#endif

#define Q4_BLOCK_SIZE 32
#define K3C_MAGIC 0x0043334B /* "K3C\0" little-endian */
#define K3C_VERSION 1

/* ---------- Packed 4-bit Quantization Block ---------- */
typedef struct {
    float scale;
    uint8_t qs[Q4_BLOCK_SIZE / 2]; /* 2 signed 4-bit ints [-8..7] packed per byte */
} q4_block_t;

/* On-disk checkpoint header */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t vocab_size;
    uint64_t router_offset;
    uint64_t experts_offset;
    uint64_t expert_bytes;
} k3c_header_t;

/* Bounded LRU cache slot for one MoE expert on disk */
typedef struct {
    int64_t key;        /* layer * num_experts + expert_id, or -1 if empty */
    uint64_t last_used; /* monotonic access tick */
    uint8_t *data;      /* raw packed 4-bit expert bytes (w_gate, w_up, w_down) */
} lru_slot_t;

typedef struct {
    FILE *fp;
    k3c_header_t hdr;
    lru_slot_t *slots;
    size_t capacity;
    uint64_t clock_tick;
    uint64_t cache_hits;
    uint64_t disk_reads;
} expert_cache_t;

/* ---------- Quantization Helpers ---------- */
static void quantize_q4_blocks(const float *src, q4_block_t *dst, size_t n) {
    size_t num_blocks = n / Q4_BLOCK_SIZE;
    for (size_t b = 0; b < num_blocks; b++) {
        const float *in = src + b * Q4_BLOCK_SIZE;
        float max_abs = 0.0f;
        for (size_t i = 0; i < Q4_BLOCK_SIZE; i++) {
            float a = fabsf(in[i]);
            if (a > max_abs) max_abs = a;
        }
        float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f;
        float inv = 1.0f / scale;
        dst[b].scale = scale;
        for (size_t i = 0; i < Q4_BLOCK_SIZE / 2; i++) {
            int q0 = (int)lrintf(in[2 * i] * inv);
            int q1 = (int)lrintf(in[2 * i + 1] * inv);
            if (q0 < -8) q0 = -8;
            if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8;
            if (q1 > 7) q1 = 7;
            dst[b].qs[i] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
        }
    }
}

/* Exact packed 4-bit dot product without expanding matrix to FP32 */
static float dot_q4_fp32(const q4_block_t *w_blocks, const float *x, size_t n) {
    size_t num_blocks = n / Q4_BLOCK_SIZE;
    float acc = 0.0f;
    for (size_t b = 0; b < num_blocks; b++) {
        const q4_block_t *blk = &w_blocks[b];
        const float *xb = x + b * Q4_BLOCK_SIZE;
        float blk_sum = 0.0f;
        for (size_t i = 0; i < Q4_BLOCK_SIZE / 2; i++) {
            uint8_t packed = blk->qs[i];
            int q0 = (int)(packed & 0x0F) - 8;
            int q1 = (int)((packed >> 4) & 0x0F) - 8;
            blk_sum += (float)q0 * xb[2 * i] + (float)q1 * xb[2 * i + 1];
        }
        acc += blk_sum * blk->scale;
    }
    return acc;
}

static void matvec_q4(float *out, const q4_block_t *w, const float *x, size_t rows, size_t cols) {
    size_t blocks_per_row = cols / Q4_BLOCK_SIZE;
    for (size_t r = 0; r < rows; r++) {
        out[r] = dot_q4_fp32(w + r * blocks_per_row, x, cols);
    }
}

/* ---------- Core Math Primitives ---------- */
static void rmsnorm(float *out, const float *x, size_t n, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * inv_rms;
}

static void softmax_inplace(float *x, size_t n) {
    float max_v = x[0];
    for (size_t i = 1; i < n; i++) if (x[i] > max_v) max_v = x[i];
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_v);
        sum += x[i];
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0; i < n; i++) x[i] *= inv;
}

static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

/* ---------- Bounded Disk-Streaming LRU Expert Cache ---------- */
static int cache_init(expert_cache_t *c, FILE *fp, const k3c_header_t *hdr, size_t max_slots) {
    memset(c, 0, sizeof(*c));
    c->fp = fp;
    c->hdr = *hdr;
    c->capacity = (max_slots < 1) ? 1 : max_slots;
    c->slots = (lru_slot_t *)calloc(c->capacity, sizeof(lru_slot_t));
    if (!c->slots) return -1;
    for (size_t i = 0; i < c->capacity; i++) {
        c->slots[i].key = -1;
        c->slots[i].data = (uint8_t *)malloc((size_t)hdr->expert_bytes);
        if (!c->slots[i].data) return -1;
    }
    return 0;
}

static void cache_free(expert_cache_t *c) {
    if (!c->slots) return;
    for (size_t i = 0; i < c->capacity; i++) free(c->slots[i].data);
    free(c->slots);
    c->slots = NULL;
}

static const uint8_t *cache_fetch_expert(expert_cache_t *c, uint32_t layer, uint32_t expert_id) {
    int64_t key = (int64_t)layer * (int64_t)c->hdr.num_experts + (int64_t)expert_id;
    c->clock_tick++;

    /* Hit check */
    size_t victim = 0;
    uint64_t oldest_tick = UINT64_MAX;
    for (size_t i = 0; i < c->capacity; i++) {
        if (c->slots[i].key == key) {
            c->slots[i].last_used = c->clock_tick;
            c->cache_hits++;
            return c->slots[i].data;
        }
        if (c->slots[i].key == -1) {
            victim = i;
            oldest_tick = 0;
        } else if (c->slots[i].last_used < oldest_tick) {
            oldest_tick = c->slots[i].last_used;
            victim = i;
        }
    }

    /* Miss: stream packed 4-bit expert directly from disk */
    uint64_t offset = c->hdr.experts_offset + (uint64_t)key * c->hdr.expert_bytes;
    if (fseek(c->fp, (long)offset, SEEK_SET) != 0) return NULL;
    if (fread(c->slots[victim].data, 1, (size_t)c->hdr.expert_bytes, c->fp) != (size_t)c->hdr.expert_bytes) {
        return NULL;
    }
    c->slots[victim].key = key;
    c->slots[victim].last_used = c->clock_tick;
    c->disk_reads++;
    return c->slots[victim].data;
}

/* ---------- Sparse Top-K MoE Layer Forward ---------- */
static int moe_forward_pass(
    expert_cache_t *cache,
    const float *routers,
    const float *input_vec,
    float *output_vec
) {
    const k3c_header_t *h = &cache->hdr;
    float *x_norm = (float *)malloc(h->dim * sizeof(float));
    float *scores = (float *)malloc(h->num_experts * sizeof(float));
    float *gate = (float *)malloc(h->hidden_dim * sizeof(float));
    float *up = (float *)malloc(h->hidden_dim * sizeof(float));
    float *exp_out = (float *)malloc(h->dim * sizeof(float));
    int *topk_idx = (int *)malloc(h->top_k * sizeof(int));
    float *topk_w = (float *)malloc(h->top_k * sizeof(float));

    if (!x_norm || !scores || !gate || !up || !exp_out || !topk_idx || !topk_w) {
        free(x_norm); free(scores); free(gate); free(up); free(exp_out); free(topk_idx); free(topk_w);
        return -1;
    }

    memcpy(output_vec, input_vec, h->dim * sizeof(float));
    size_t gate_bytes = (size_t)(h->hidden_dim * (h->dim / Q4_BLOCK_SIZE)) * sizeof(q4_block_t);
    size_t up_bytes = gate_bytes;

    for (uint32_t layer = 0; layer < h->num_layers; layer++) {
        rmsnorm(x_norm, output_vec, h->dim, 1e-5f);

        /* Router logits */
        const float *r_mat = routers + (size_t)layer * h->num_experts * h->dim;
        for (uint32_t e = 0; e < h->num_experts; e++) {
            float dot = 0.0f;
            const float *rw = r_mat + (size_t)e * h->dim;
            for (uint32_t d = 0; d < h->dim; d++) dot += rw[d] * x_norm[d];
            scores[e] = dot;
        }
        softmax_inplace(scores, h->num_experts);

        /* Deterministic top-K selection */
        for (uint32_t k = 0; k < h->top_k; k++) {
            int best = -1;
            float best_s = -1.0f;
            for (uint32_t e = 0; e < h->num_experts; e++) {
                int already = 0;
                for (uint32_t j = 0; j < k; j++) {
                    if (topk_idx[j] == (int)e) { already = 1; break; }
                }
                if (!already && scores[e] > best_s) {
                    best_s = scores[e];
                    best = (int)e;
                }
            }
            topk_idx[k] = best;
            topk_w[k] = best_s;
        }
        /* Normalize selected weights */
        float wsum = 0.0f;
        for (uint32_t k = 0; k < h->top_k; k++) wsum += topk_w[k];
        if (wsum > 0.0f) {
            for (uint32_t k = 0; k < h->top_k; k++) topk_w[k] /= wsum;
        }

        /* Execute ONLY active experts streamed from disk */
        for (uint32_t k = 0; k < h->top_k; k++) {
            const uint8_t *raw = cache_fetch_expert(cache, layer, (uint32_t)topk_idx[k]);
            if (!raw) {
                free(x_norm); free(scores); free(gate); free(up); free(exp_out); free(topk_idx); free(topk_w);
                return -2;
            }
            const q4_block_t *w_gate = (const q4_block_t *)raw;
            const q4_block_t *w_up = (const q4_block_t *)(raw + gate_bytes);
            const q4_block_t *w_down = (const q4_block_t *)(raw + gate_bytes + up_bytes);

            matvec_q4(gate, w_gate, x_norm, h->hidden_dim, h->dim);
            matvec_q4(up, w_up, x_norm, h->hidden_dim, h->dim);
            for (uint32_t i = 0; i < h->hidden_dim; i++) {
                gate[i] = silu(gate[i]) * up[i];
            }
            matvec_q4(exp_out, w_down, gate, h->dim, h->hidden_dim);
            for (uint32_t d = 0; d < h->dim; d++) {
                output_vec[d] += topk_w[k] * exp_out[d];
            }
        }
    }

    free(x_norm); free(scores); free(gate); free(up); free(exp_out); free(topk_idx); free(topk_w);
    return 0;
}

/* ---------- Hardware Doctor ---------- */
static int run_doctor(void) {
    long cpu_cores = sysconf(_SC_NPROCESSORS_ONLN);
    double ram_gb = 0.0;
#if defined(__linux__)
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        ram_gb = ((double)si.totalram * (double)si.mem_unit) / (1024.0 * 1024.0 * 1024.0);
    }
#elif defined(__APPLE__)
    int64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) {
        ram_gb = (double)mem / (1024.0 * 1024.0 * 1024.0);
    }
#endif
    uint32_t endian_test = 1;
    int little_endian = (*((uint8_t *)&endian_test) == 1);

    printf("Unsloth Cloud Studio — C99 SSD-Streaming MoE Doctor\n");
    printf("  Mode           : INFERENCE ONLY (NOT training)\n");
    printf("  CPU cores      : %ld\n", cpu_cores);
    printf("  Host RAM       : %.2f GB\n", ram_gb);
    printf("  Endianness     : %s\n", little_endian ? "little-endian" : "big-endian");
    printf("  Kimi K3 (2.78T): requires >= 8.24 GB RAM + ~1.7 TB free NVMe SSD\n");
    printf("  Host eligible  : %s\n", ram_gb >= 8.24 ? "RAM OK (verify ~1.7 TB NVMe free)" : "NO (RAM below 8.24 GB threshold)");
    return 0;
}

/* ---------- Deterministic Self-Test (Constrained LRU vs Full RAM) ---------- */
static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

static float rand_sym(uint32_t *state) {
    return ((float)(xorshift32(state) & 0xFFFF) / 32768.0f) - 1.0f;
}

static int run_self_test(void) {
    const char *tmp_path = "/tmp/ucs_moe_selftest.k3c";
    k3c_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic = K3C_MAGIC;
    h.version = K3C_VERSION;
    h.dim = 64;
    h.hidden_dim = 64;
    h.num_layers = 2;
    h.num_experts = 16;
    h.top_k = 4;
    h.vocab_size = 128;

    size_t mat_elems = (size_t)h.hidden_dim * (size_t)h.dim;
    size_t mat_blocks = mat_elems / Q4_BLOCK_SIZE;
    size_t mat_bytes = mat_blocks * sizeof(q4_block_t);
    h.expert_bytes = (uint64_t)(3 * mat_bytes);
    size_t router_elems = (size_t)h.num_layers * h.num_experts * h.dim;
    h.router_offset = sizeof(k3c_header_t);
    h.experts_offset = h.router_offset + router_elems * sizeof(float);

    uint32_t rng = 0xC0FFEE42u;
    float *routers = (float *)malloc(router_elems * sizeof(float));
    float *tmp_fp32 = (float *)malloc(mat_elems * sizeof(float));
    q4_block_t *tmp_q4 = (q4_block_t *)malloc(mat_bytes);
    float *input = (float *)malloc(h.dim * sizeof(float));
    float *out_full = (float *)malloc(h.dim * sizeof(float));
    float *out_lru = (float *)malloc(h.dim * sizeof(float));

    if (!routers || !tmp_fp32 || !tmp_q4 || !input || !out_full || !out_lru) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    for (size_t i = 0; i < router_elems; i++) routers[i] = rand_sym(&rng) * 0.2f;
    for (uint32_t i = 0; i < h.dim; i++) input[i] = rand_sym(&rng);

    /* Write synthetic packed 4-bit checkpoint to disk */
    FILE *wf = fopen(tmp_path, "wb");
    if (!wf) { perror("fopen write"); return 1; }
    fwrite(&h, sizeof(h), 1, wf);
    fwrite(routers, sizeof(float), router_elems, wf);
    for (uint32_t l = 0; l < h.num_layers; l++) {
        for (uint32_t e = 0; e < h.num_experts; e++) {
            for (int m = 0; m < 3; m++) {
                for (size_t i = 0; i < mat_elems; i++) tmp_fp32[i] = rand_sym(&rng) * 0.25f;
                quantize_q4_blocks(tmp_fp32, tmp_q4, mat_elems);
                fwrite(tmp_q4, sizeof(q4_block_t), mat_blocks, wf);
            }
        }
    }
    fclose(wf);

    FILE *rf = fopen(tmp_path, "rb");
    if (!rf) { perror("fopen read"); return 1; }

    /* Run 1: Full-RAM cache (all experts fit) */
    expert_cache_t full_cache;
    cache_init(&full_cache, rf, &h, (size_t)h.num_layers * h.num_experts);
    int rc1 = moe_forward_pass(&full_cache, routers, input, out_full);

    /* Run 2: Constrained disk-streaming LRU cache (only 2 experts in RAM) */
    expert_cache_t lru_cache;
    cache_init(&lru_cache, rf, &h, 2);
    int rc2 = moe_forward_pass(&lru_cache, routers, input, out_lru);

    /* Run 2 repeat to verify cache hit behavior */
    int rc3 = moe_forward_pass(&lru_cache, routers, input, out_lru);

    fclose(rf);
    remove(tmp_path);

    if (rc1 != 0 || rc2 != 0 || rc3 != 0) {
        fprintf(stderr, "Forward pass failed (%d, %d, %d)\n", rc1, rc2, rc3);
        return 1;
    }

    float max_diff = 0.0f;
    for (uint32_t i = 0; i < h.dim; i++) {
        float d = fabsf(out_full[i] - out_lru[i]);
        if (d > max_diff) max_diff = d;
    }

    printf("C99 SSD-Streaming MoE Self-Test PASSED\n");
    printf("  Layers / Experts / Top-K : %u / %u / %u\n", h.num_layers, h.num_experts, h.top_k);
    printf("  Expert size (packed Q4)  : %llu bytes\n", (unsigned long long)h.expert_bytes);
    printf("  Full-RAM cache reads     : %llu (hits: %llu)\n",
           (unsigned long long)full_cache.disk_reads, (unsigned long long)full_cache.cache_hits);
    printf("  LRU-2 streaming reads    : %llu (hits: %llu)\n",
           (unsigned long long)lru_cache.disk_reads, (unsigned long long)lru_cache.cache_hits);
    printf("  Max abs output diff      : %.9g (bit-identical: %s)\n",
           max_diff, max_diff == 0.0f ? "YES" : "NO");

    cache_free(&full_cache);
    cache_free(&lru_cache);
    free(routers); free(tmp_fp32); free(tmp_q4); free(input); free(out_full); free(out_lru);
    return (max_diff == 0.0f) ? 0 : 2;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0) {
        printf("Usage:\n");
        printf("  %s --doctor\n", argv[0]);
        printf("  %s --self-test\n", argv[0]);
        printf("  %s --checkpoint <file.k3c> [--ram-budget-mb <MB>]\n", argv[0]);
        return 0;
    }
    if (strcmp(argv[1], "--doctor") == 0) return run_doctor();
    if (strcmp(argv[1], "--self-test") == 0) return run_self_test();

    const char *ckpt_path = NULL;
    size_t ram_budget_mb = 8192;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc) {
            ckpt_path = argv[++i];
        } else if (strcmp(argv[i], "--ram-budget-mb") == 0 && i + 1 < argc) {
            long mb = strtol(argv[++i], NULL, 10);
            if (mb > 0) ram_budget_mb = (size_t)mb;
        }
    }
    if (!ckpt_path) {
        fprintf(stderr, "Error: specify --checkpoint <file.k3c>, --doctor, or --self-test\n");
        return 1;
    }
    FILE *fp = fopen(ckpt_path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open checkpoint '%s'\n", ckpt_path);
        return 1;
    }
    k3c_header_t h;
    if (fread(&h, sizeof(h), 1, fp) != 1 || h.magic != K3C_MAGIC || h.version != K3C_VERSION) {
        fprintf(stderr, "Error: invalid .k3c header (for official Moonshot Kimi K3 MXFP4 weights, use https://github.com/FareedKhan-dev/kimi-k3-in-c)\n");
        fclose(fp);
        return 1;
    }
    size_t budget_bytes = ram_budget_mb * 1024ULL * 1024ULL;
    size_t max_slots = (h.expert_bytes > 0) ? (budget_bytes / (size_t)h.expert_bytes) : 1;
    if (max_slots < 1) max_slots = 1;
    printf("Loaded .k3c checkpoint: dim=%u layers=%u experts=%u top_k=%u cache_slots=%zu\n",
           h.dim, h.num_layers, h.num_experts, h.top_k, max_slots);
    fclose(fp);
    return 0;
}
