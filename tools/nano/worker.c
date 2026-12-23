/* MXFP4 worker for distributed Mistral 5 Nano. Use the same GGUF
 * reader and MXFP4 definitions as the pinned head. Only this executable
 * includes the CPU translation unit. The ordinary Fronk node is unchanged. */
#define FRONK_NANO_WORKER 1
#include "ds4.c"

enum { MAX_ROWS = 512, MAX_LATENT = 768, MAX_ROUTES = 10, MAX_FF = 4096 };
static ds4_model model;
static const ds4_tensor *up[DS4_MAX_LAYER], *down[DS4_MAX_LAYER];
static unsigned first, limit, latent, hidden, routes;
static float mid[MAX_FF];
static union {
    uint32_t ids[MAX_ROWS * (MAX_LATENT + 2 * MAX_ROUTES)];
    float values[MAX_ROWS * (MAX_LATENT + 2 * MAX_ROUTES)];
} request;
static struct {
    uint32_t header[8];
    float sum[MAX_ROWS * MAX_LATENT];
} reply;

static void load_model(const char *path) {
    model_open(&model, path, false, false);
    config_validate_model(&model);
    if (DS4_MODEL_VARIANT != DS4_VARIANT_MISTRAL5_NANO &&
        DS4_MODEL_VARIANT != DS4_VARIANT_MISTRAL5_MINI)
        ds4_die("expected Mistral 5 Nano or the synthetic Mini");
    latent = g_ds4_m5.expert_latent_dim;
    hidden = DS4_N_FF_EXP;
    routes = DS4_N_EXPERT_USED;
    if (!latent || latent > MAX_LATENT || latent % 32 || !hidden || hidden > MAX_FF ||
        hidden % 32 || !routes || routes > MAX_ROUTES || g_ds4_m5.sqrelu_clamp != 16.f)
        ds4_die("unsupported Nano geometry");
    unsigned layers = 0;
    for (unsigned i = 0; i < DS4_N_LAYER; i++) {
        if (!ds4_m5_is_moe(i)) continue;
        up[i] = required_tensorf(&model, "blk.%u.ffn_up_exps.weight", i);
        down[i] = required_tensorf(&model, "blk.%u.ffn_down_exps.weight", i);
        tensor_expect_layout(up[i], DS4_TENSOR_MXFP4, 3, latent, hidden, DS4_N_EXPERT);
        tensor_expect_layout(down[i], DS4_TENSOR_MXFP4, 3, hidden, latent, DS4_N_EXPERT);
        layers++;
    }
    if (!layers) ds4_die("no routed layers");
    fprintf(stderr, "nano-worker: %u routed layers, %u experts, %u routes, %u x %u MXFP4\n",
            layers, DS4_N_EXPERT, routes, latent, hidden);
}

/* Read only the assigned blocks, including the matching columns of down.
 * Keep the reference's double accumulator and FP32 projection boundary. */
static float dot(const uint8_t *block, const float *x, unsigned n) {
    double sum = 0;
    for (unsigned i = 0; i < n; i += 32, block += 17) {
        float scale = ds4_e8m0_to_f32(block[0]);
        for (unsigned j = 0; j < 32; ++j) {
            unsigned q = block[1 + j % 16];
            float w = scale * ds4_mxfp4_values[j < 16 ? q & 15 : q >> 4];
            sum += (double)w * x[i + j];
        }
    }
    return (float)sum;
}

static int evaluate(unsigned il, unsigned rows) {
    size_t nr = rows * routes;
    const float *gate = request.values + nr, *x = gate + nr;
    const uint8_t *u = tensor_data(&model, up[il]), *v = tensor_data(&model, down[il]);
    size_t ustride = latent / 32 * 17, vstride = hidden / 32 * 17;
    for (size_t j = 0; j < nr; j++) {
        if (request.ids[j] >= DS4_N_EXPERT || !isfinite(gate[j]) || gate[j] < 0) return 0;
        for (size_t a = j - j % routes; a < j; a++)
            if (request.ids[a] == request.ids[j]) return 0;
    }
    for (unsigned j = 0; j < rows * latent; j++)
        if (!isfinite(x[j])) return 0;
    memset(reply.sum, 0, rows * latent * sizeof(float));
    for (size_t j = 0; j < nr; j++) {
        if (gate[j] == 0) continue; /* Cached contribution stays on the head. */
        size_t e = request.ids[j], base = j / routes * latent;
        for (unsigned h = first; h < limit; h++)
            mid[h] = dot(u + (e * hidden + h) * ustride, x + base, latent);
        m5_sqrelu_inplace(mid + first, limit - first, 16.f);
        for (unsigned d = 0; d < latent; d++) {
            const uint8_t *p = v + (e * latent + d) * vstride + first / 32 * 17;
            reply.sum[base + d] += gate[j] * dot(p, mid + first, limit - first);
        }
    }
    for (unsigned j = 0; j < rows * latent; j++)
        if (!isfinite(reply.sum[j])) return 0;
    return 1;
}

/* Return -1 only on clean EOF at a frame boundary. The control stream is
 * private to this process pair or comes from an authenticated Fronk link. */
static int transfer(void *buf, size_t size, int writing) {
    int rc = fn_node_io(STDIN_FILENO, buf, size, writing, (latent + 2 * routes) * 4);
    if (rc >= 0) return rc;
    size_t off = 0;
    while (off < size) {
        char *pos = (char *)buf + off;
        ssize_t n = writing ? write(STDOUT_FILENO, pos, size-off) : read(STDIN_FILENO, pos, size-off);
        if (n < 0 && errno == EINTR) continue;
        if (!n && !writing && !off) return -1;
        if (n <= 0) return 0;
        off += (size_t)n;
    }
    return 1;
}

static int serve(void) {
    for (uint32_t seq = 1; seq; seq++) {
        uint32_t *h = reply.header;
        int rc = transfer(h, sizeof(reply.header), 0);
        if (rc < 0) return seq > 1 ? 0 : 1;
        if (!rc || h[0] != 0x314e5246u || h[1] != seq || !ds4_m5_is_moe(h[2]) ||
            !h[3] || h[3] > MAX_ROWS || h[4] != latent || h[5] != routes ||
            h[6] != DS4_N_EXPERT || h[7] != hidden) return 1;
        size_t bytes = h[3] * (latent + 2 * routes) * 4;
        if (transfer(&request, bytes, 0) != 1 || !evaluate(h[2], h[3]) ||
            transfer(&reply, 32 + h[3] * latent * 4, 1) != 1) return 1;
    }
    return 1;
}

/* The control stream stays separate from the inference sequence space.
 * Profile a single decode row at the first routed layer. Keep the weights
 * warm across the sweep, just as in Fronk's resident compute calibration. */
static int plan_range(unsigned cap) {
    enum { PLAN = 0x324e5246u, SWEEP = 5, PROBES = 5 };
    if (!cap || cap > hidden / 32) return 0;
    unsigned il = 0;
    while (il < DS4_N_LAYER && !up[il]) il++;
    if (il == DS4_N_LAYER) return 0;
    for (unsigned j = 0; j < routes; j++) {
        request.ids[j] = j;
        request.values[routes + j] = 1.f / routes;
    }
    for (unsigned j = 0; j < latent; j++)
        request.values[2 * routes + j] = sinf((float)j / 17.f);
    unsigned points = cap < SWEEP ? cap : SWEEP;
    uint64_t times[SWEEP];
    first = 0;
    limit = 32 * points;
    if (!evaluate(il, 1)) return 0;
    for (unsigned i = 0; i < points; i++) {
        limit = (i + 1) * 32;
        uint64_t ns[3];
        for (unsigned s = 0; s < 3; s++) {
            uint64_t start = net_now_ns();
            if (!evaluate(il, 1)) return 0;
            ns[s] = net_now_ns() - start;
        }
        uint64_t lo = ns[0] < ns[1] ? ns[0] : ns[1];
        uint64_t hi = ns[0] > ns[1] ? ns[0] : ns[1];
        times[i] = ns[2] < lo ? lo : ns[2] > hi ? hi : ns[2];
    }
    uint32_t msg[4] = {PLAN, hidden, cap, PROBES};
    if (transfer(msg, sizeof msg, 1) != 1 ||
        transfer(times, points * sizeof(*times), 1) != 1) return 0;
    unsigned char probe[32 + (MAX_LATENT + 2 * MAX_ROUTES) * 4];
    for (unsigned i = 0; i < PROBES; i++) {
        if (transfer(probe, 32 + (latent + 2 * routes) * 4, 0) != 1 ||
            transfer(probe, 32 + latent * 4, 1) != 1) return 0;
    }
    if (transfer(msg, sizeof msg, 0) != 1 || msg[0] != PLAN || msg[3] != hidden ||
        msg[1] > msg[2] || msg[2] > hidden || msg[1] % 32 || msg[2] % 32 ||
        msg[2] - msg[1] > cap * 32) return 0;
    first = msg[1];
    limit = msg[2];
    return 1;
}

static unsigned number(const char *arg, unsigned maximum) {
    char *end;
    unsigned long value = strtoul(arg, &end, 10);
    if (!*arg || *end || strspn(arg, "0123456789") != strlen(arg) || value > maximum)
        ds4_die("invalid Nano node or slice count");
    return (unsigned)value;
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 2) return 2;
    load_model(argv[1]);
    if (argc == 2) {
        model_close(&model);
        return 0;
    }
    if (!strcmp(argv[2], "--plan")) {
        if (!plan_range(number(argv[3], MAX_FF / 32))) return 2;
        if (first == limit) {
            model_close(&model);
            return 0;
        }
    } else {
        /* Fixed partitions are used by the numerical replay tests. */
        unsigned rank = number(argv[2], 21), count = number(argv[3], 21), blocks = hidden / 32;
        if (rank >= count || count > blocks) return 2;
        first = (blocks * rank / count) * 32;
        limit = (blocks * (rank + 1) / count) * 32;
    }
    if (!fn_node_open(STDIN_FILENO)) return 2;
    uint32_t ready[4] = {0x314e5246u, first, limit, hidden};
    if (transfer(ready, sizeof ready, 1) != 1) return 1;
    int result = serve();
    if (result) fprintf(stderr, "nano-worker: invalid or incomplete exchange\n");
    model_close(&model);
    return result;
}
