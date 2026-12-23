/* Private single-session CLI adapter. FDs are prepared and authenticated by
 * link.py. Only the base model's routed contributions leave DwarfStar. */
#include <sys/socket.h>
#include "datagram.h"
#include <sys/time.h>
#include <signal.h>
#include <poll.h>
#include <time.h>
#include <pthread.h>
static double fn_us(void) {
    struct timespec tv;
    clock_gettime(CLOCK_MONOTONIC, &tv);
    return 1e6 * tv.tv_sec + 1e-3 * tv.tv_nsec;
}
typedef struct {
    uint32_t layer, rows, uniq, common;
    double gap, send, dispatch, rx[4], merge, total;
    double host_us, gpu_begin, gpu_end;
    double submit, route_begin, route_end, tx[21];
} fn_trace_row;
#define FN_TRACES 65536
static fn_trace_row fn_trace[FN_TRACES];
static _Thread_local bool fn_chain;
static int fn_depth(void) {
    const char *s = getenv("FRONK_MTP_DEPTH");
    if (!s || !strcmp(s, "1")) return 1;
    if (!strcmp(s, "2")) return 2;
    if (!strcmp(s, "3")) return 3;
    char *end;
    long depth = strtol(s, &end, 10);
    if (!*end && depth >= 4 && depth <= 15 && getenv("FRONK_TREE_ROWS") &&
        strcmp(getenv("FRONK_TREE_ROWS"), "0"))
        return (int)depth;
    fprintf(stderr, "FRONK_MTP_DEPTH must be 1 to 3, or 4 to 15 for trees\n");
    exit(2);
}
/* Each four-bit field is zero for a linear step, otherwise parent index
 * plus one. The root is row zero. Sixteen rows fit in one dispatch word. */
#ifdef __APPLE__
extern _Thread_local uint64_t fronk_m5_parents;
#else
static _Thread_local uint64_t fronk_m5_parents;
#endif
static _Thread_local bool fn_verifying;
static unsigned fn_tree_rows(void) {
    const char *s = getenv("FRONK_TREE_ROWS");
    if (!s || !strcmp(s, "0")) return 0;
    char *end = NULL;
    long rows = strtol(s, &end, 10);
    if (!*end && rows >= 3 && rows <= 16 && fn_depth() >= 2 && rows > fn_depth()) return (unsigned)rows;
    fprintf(stderr, "incompatible tree size\n");
    exit(2);
}
static unsigned fn_storage(void) {
    unsigned n = fn_tree_rows();
    return n ? n - 1 : (unsigned)fn_depth();
}
static struct {
    unsigned cycles, forks, right, chosen;
    bool budget, raw_chain;
    unsigned skipped, pruned, history, history_rows;
    float prune_gap;
    float fork_gap, extend_gap;
    int fd[21], count;
    fn_endpoint *links;
    bool udp, gdp, top;
    bool direct, collecting, relay;
    const void *payload;
    unsigned forwarded, nrelay;
    bool quick;
    unsigned extra;
    bool events;
    unsigned event_rounds, verify_buffers, decode_buffers;
    unsigned ngdp, ntop, ntie;
    unsigned datagrams, retries, discarded;
    uint32_t seq, hdr[8];
    float *sum;
    int32_t *ids;
    float *weights, *latent;
    size_t rows;
    uint8_t *packet, *responses;
    bool trace, barrier, serial, hot, warm;
    unsigned seeded[44], loaded, hits, lookups, bypassed, pred;
    bool configured, decode, learn, adaptive, parallel;
    bool live, pending;
    unsigned slot, loading_key, promoted, io_errors, visits[44];
    uint16_t heat[44][512];
    unsigned step, filled;
    uint64_t up, dn;
    unsigned usage[44][512], quota[44];
    uint8_t prior[44][512];
#ifdef __APPLE__
    dispatch_group_t sends, reload, returns;
    int failed_io[2];
    int failed[21];
#endif
    double fill_us;
    double sent, last;
    fn_trace_row *row;
} fn;
void fn_decode_start(void) {
    fn.decode = true;
    if (fn.trace) fprintf(stderr, "frbegin %u\n", fn.seq);
}
static void fn_die(const char *where) {
    fprintf(stderr, "fronk-nano: incomplete step %u (%s), refusing output\n", fn.seq, where);
    fflush(stderr);
    /* Do not report a failed exchange as complete or free live I/O buffers. */
    _Exit(76);
}
#ifdef __APPLE__
static struct {
    // The first 512 extras cover the tail in disjoint bands. The other
    // 256 are drawn from this session only. These IDs are proposals.
    uint32_t pool, extras[768], cursor, prevrow, windows, short_calls, high;
    bool prev_valid;
    double select_us;
    int alt;
    float gap;
} fdraft;
static void fn_draft_config(void) {
    const char *p = getenv("FRONK_DRAFT_POOL");
    fdraft.pool = p ? (unsigned)strtoul(p, NULL, 10) : 0;
    if (fdraft.pool) {
        if (!fn.warm || DS4_N_EMBD != 3072 || DS4_N_VOCAB != 262144 ||
            (fdraft.pool != 16384 && fdraft.pool != 32768 && fdraft.pool != 65536 && fdraft.pool != 131072))
            fn_die("draft pool");
        for (unsigned j = 0; j < 768; ++j)
            fdraft.extras[j] = 262143u - j;
    }
}

typedef struct {
    int id, alt;
    float hi, lo;
} fn_best;
static inline void fn_offer(fn_best *v, int id, float s) {
    if (s > v->hi || (s == v->hi && id < v->id)) {
        v->lo = v->hi;
        v->alt = v->id;
        v->hi = s;
        v->id = id;
    } else if (s > v->lo || (s == v->lo && id < v->alt)) {
        v->lo = s;
        v->alt = id;
    }
}
static void fn_short_end(const float *scores, int32_t *winner) {
    fn_best v = {-1, -1, -FLT_MAX, -FLT_MAX};
    if (!scores || !winner) fn_die("short projection");
    for (unsigned r = 0; r < fdraft.pool; ++r)
        fn_offer(&v, (int)r, scores[r]);
    for (unsigned j = 0; j < 768; ++j) {
        const int id = (int)fdraft.extras[j];
        if (id != v.id && id != v.alt) fn_offer(&v, id, scores[fdraft.pool + j]);
    }
    if (v.id < 0 || v.alt < 0 || !isfinite(v.hi - v.lo)) fn_die("short rank");
    *winner = v.id;
    fdraft.alt = v.alt;
    fdraft.gap = v.hi - v.lo;
    fdraft.high += v.id >= (int)fdraft.pool;
    ++fdraft.short_calls;
}
#endif

/* While the verifier is waiting on slices, prepare a possible
 * continuation for each possible stopping row. Read only the old committed
 * checkpoint. Never share draft state, KV or residuals between siblings. */
typedef struct {
    int ids[16];
    unsigned count, match;
} fn_continuation;
static struct {
    bool enabled, used;
    const int *past, *tok;
    const unsigned *parent;
    unsigned n, past_n, next, expected, scans, uses, offered, kept;
    fn_continuation candidate[16], ready;
} lookup;
static void fn_report(void) {
    if (fn.quick) fprintf(stderr,"frreturn calls=%u extra=%u\n",fn.forwarded,fn.extra);
    if (fn.cycles)
        fprintf(stderr, "frbuffers cycles=%u verify=%u total=%u grouped=%u\n",
                fn.cycles, fn.verify_buffers, fn.decode_buffers, fn.event_rounds);
    if (fn.links)
        fprintf(stderr, "frudp rounds=%u retries=%u discarded=%u\n", fn.datagrams, fn.retries, fn.discarded);
#ifdef __APPLE__
    if (fdraft.pool)
        fprintf(stderr, "frhint drafts=%u prefix=%u high=%u waits=%u selection_us=%.2f\n", fdraft.short_calls,
                fdraft.pool, fdraft.high, fdraft.windows, fdraft.select_us);
    if (fn.returns) {
        dispatch_group_wait(fn.returns, DISPATCH_TIME_FOREVER);
        dispatch_release(fn.returns);
        fprintf(stderr, "frdirect completed=%u\n", fn.forwarded);
    }
    if (fn.relay) fprintf(stderr, "frrelay projections=%u\n", fn.nrelay);
    if (fn.gdp || fn.top) fprintf(stderr, "frmetal gdp=%u top=%u fallback=%u\n", fn.ngdp, fn.ntop, fn.ntie);
    if (fn.reload) {
        dispatch_group_wait(fn.reload, DISPATCH_TIME_FOREVER);
        dispatch_release(fn.reload);
        fprintf(stderr, "frlive published=%u pending=%u errors=%u\n", fn.promoted, fn.pending, fn.io_errors);
    }
    if (fn.sends) {
        dispatch_group_wait(fn.sends, DISPATCH_TIME_FOREVER);
        dispatch_release(fn.sends);
    }
#endif
    free(fn.links);
    if (lookup.enabled)
        fprintf(stderr, "frlook scans=%u cycles=%u offered=%u accepted=%u\n", lookup.scans, lookup.uses,
                lookup.offered, lookup.kept);
    if (fn.budget)
        fprintf(stderr, "frbudget cycles=%u pruned=%u siblings=%u\n", fn.cycles, fn.pruned, fn.skipped);
    if (fn.cycles)
        fprintf(stderr, "frbranches cycles=%u forks=%u right=%u accepted=%u\n", fn.cycles, fn.forks, fn.right,
                fn.chosen);
    if (fn.warm)
        fprintf(stderr, "frpredictor loaded=%u calls=%u fill_us=%.2f\n", fn.filled, fn.pred, fn.fill_us);
    if (fn.learn && fn.decode)
        for (unsigned il = 0; il < 44; ++il)
            if (ds4_m5_is_moe(il)) {
                fprintf(stderr, "frusage %u", il);
                for (unsigned j = 0; j < 512; ++j)
                    fprintf(stderr, " %u", fn.usage[il][j]);
                fputc('\n', stderr);
            }
    if (fn.hot)
        fprintf(stderr, "frcache loaded=%u hits=%u lookups=%u bypassed=%u\n", fn.loaded, fn.hits, fn.lookups,
                fn.bypassed);
    fprintf(stderr, "fronk-nano: workers=%d completed=%u rows=%zu\n", fn.count, fn.seq, fn.rows);
    if (fn.trace) {
        for (uint32_t i = 0; i < fn.seq && i < FN_TRACES; i++) {
            const fn_trace_row *r = fn_trace + i;
            fprintf(stderr, "frprof %u %u %u %u %u %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n", i + 1,
                    r->layer, r->rows, r->uniq, r->common, r->gap, r->send, r->dispatch, r->rx[0], r->rx[1],
                    r->rx[2], r->rx[3], r->merge, r->total);
            /* Key by the new sequence. The first four fields split the
             * return-to-fanout gap. The last two time successful sendmsg. */
            if (r->route_end && i+1<fn.seq && i+1<FN_TRACES) {
                const fn_trace_row *q=r+1;
                double first=q->tx[0],last=first;
                for (int j=1;j<fn.count;++j) {
                    if (q->tx[j]<first) first=q->tx[j];
                    if (q->tx[j]>last) last=q->tx[j];
                }
                if (first>0 && q->layer>r->layer && q->rows==r->rows)
                    fprintf(stderr,"frgap %u %.2f %.2f %.2f %.2f %.2f %.2f\n", i+2,
                            r->submit, r->route_begin-r->host_us-r->total-r->submit,
                            r->route_end-r->route_begin, q->host_us-r->route_end, first, last);
            }
            if (r->host_us && r->gpu_end > r->gpu_begin)
                fprintf(stderr, "frmix %u %.3f %.3f\n", i + 1, r->gpu_begin - r->host_us,
                        r->gpu_end - r->host_us);
        }
    }
    free(fn.packet);
    free(fn.sum);
    free(fn.responses);
}
static bool fn_active(void) {
    if (fn.count) return true;
    const char *p = getenv("FRONK_NANO_FDS");
    if (!p) return false;
    signal(SIGPIPE, SIG_IGN);
    struct timeval t = {.tv_sec = 120, .tv_usec = 0};
    for (;;) {
        char *end = NULL;
        long fd = strtol(p, &end, 10);
        if (fd < 3 || fd > INT_MAX || end == p || fn.count == 21 ||
            setsockopt((int)fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof(t)) ||
            setsockopt((int)fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t)))
            fn_die("worker fd");
        for (int i = 0; i < fn.count; i++)
            if (fn.fd[i] == fd) fn_die("duplicate");
        fn.fd[fn.count++] = (int)fd;
        if (!*end) break;
        if (*end != ',') fn_die("fd syntax");
        p = end + 1;
    }
    const char *udp = getenv("FRONK_UDP_CONFIG");
    if (udp) {
        const int cfg = atoi(udp);
        fn.links = xcalloc(fn.count, sizeof(*fn.links));
        for (int i = 0; i < fn.count; ++i)
            if (cfg < 3 || !fn_udp_open(fn.links + i, cfg, fn.fd[i])) fn_die("UDP endpoint");
        close(cfg);
    }
    if (getenv("FRONK_PARALLEL") && !strcmp(getenv("FRONK_PARALLEL"), "1")) {
#ifdef __APPLE__
        if (!fn.links || !(fn.sends = dispatch_group_create())) fn_die("UDP overlap");
        fn.parallel = true;
#else
        fn_die("Metal head required");
#endif
    }
    fn.learn = getenv("FRONK_LEARN") && !strcmp(getenv("FRONK_LEARN"), "1");
    fn.trace = getenv("FRONK_TRACE") != NULL;
    lookup.enabled = getenv("FRONK_LOOKBACK") && !strcmp(getenv("FRONK_LOOKBACK"), "1");
    fn.raw_chain = getenv("FRONK_RAW_CHAIN") && !strcmp(getenv("FRONK_RAW_CHAIN"), "1");
    fn.budget = getenv("FRONK_PRUNE_GAP") != NULL;
    if (fn.budget) {
        fn.prune_gap = strtof(getenv("FRONK_PRUNE_GAP"), NULL);
        if (!fn_tree_rows() || !(fn.prune_gap >= 0 && fn.prune_gap <= 100)) fn_die("tree budget");
    }
    if (fn_tree_rows()) {
        const char *a = getenv("FRONK_FORK_GAP"), *b = getenv("FRONK_EXTEND_GAP");
        if (!a || !b) fn_die("missing confidence settings");
        fn.fork_gap = strtof(a, NULL);
        fn.extend_gap = strtof(b, NULL);
        if (!(fn.fork_gap >= 0 && fn.fork_gap <= 100 && fn.extend_gap >= 0 && fn.extend_gap <= 100))
            fn_die("confidence settings");
    }
    fn.quick = getenv("FRONK_QUICK_RETURN") && !strcmp(getenv("FRONK_QUICK_RETURN"),"1");
    fn.events = getenv("FRONK_METAL_EVENTS") && !strcmp(getenv("FRONK_METAL_EVENTS"),"1");
    fn.barrier = getenv("FRONK_BARRIER") != NULL;
    fn.serial = getenv("FRONK_SERIAL") != NULL;
    fn.hot = getenv("FRONK_HOT") != NULL;
    fn.warm = getenv("FRONK_WARM_MTP") && !strcmp(getenv("FRONK_WARM_MTP"), "1");
#ifdef __APPLE__
    fn_draft_config();
    fn.relay = getenv("FRONK_RELAY") && !strcmp(getenv("FRONK_RELAY"), "1");
    fn.gdp = getenv("FRONK_GDP6") && !strcmp(getenv("FRONK_GDP6"), "1");
    fn.top = getenv("FRONK_TOP1") && !strcmp(getenv("FRONK_TOP1"), "1");
    if (getenv("FRONK_LIVE") && !strcmp(getenv("FRONK_LIVE"), "1")) {
        if (!fn.warm || !fn.hot || !(fn.reload = dispatch_group_create())) fn_die("live cache");
        fn.live = true;
    }
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
#ifdef __APPLE__
    if (getenv("FRONK_DIRECT") && !strcmp(getenv("FRONK_DIRECT"), "1")) {
        if (!fn.parallel || fn.barrier || fn.serial || !fn.hot || !(fn.returns = dispatch_group_create()))
            fn_die("direct mode");
        for (int i = 0; i < fn.count; i++)
            if (!fn.links[i].express) fn_die("connected UDP required");
        fn.direct = true;
    }
#endif
    if (fn.quick && (!fn.direct || fn.events || !fn_tree_rows())) fn_die("quick return mode");
    if (fn.events && (!fn.direct || !fn_tree_rows() || !fn.warm || !fn.hot)) fn_die("event mode");
    fn.responses = xmalloc(fn.count * (32 + 512u * 768u * 4));
    fn.sum = xmalloc(512u * 768u * 4);
    fn.packet = xmalloc(32 + 512u * (768 + 20) * 4);
    atexit(fn_report);
    return true;
}
static void fn_io(int fd, void *b, size_t n, bool out) {
    char *p = b;
    while (n) {
        ssize_t r = out ? write(fd, p, n) : read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) fn_die(out ? "send" : "receive");
        p += r;
        n -= (size_t)r;
    }
}
/* Produce the route directly into its one shared outgoing frame. */
static void fn_prepare(uint32_t t, uint32_t k, uint32_t d) {
    if (!t || t > 512 || !k || k > 10 || !d || d > 768) fn_die("dimensions");
    fn.ids = (int32_t *)(fn.packet + 32);
    fn.weights = (float *)(fn.packet + 32 + t * k * 4);
    fn.latent = (float *)(fn.packet + 32 + t * k * 8);
}
/* During a batched verification the router has already finished writing
 * latent. Mixer and local experts only read it. Hold that view until every
 * reply or retry has completed. Authenticate the exact ordinary wire image. */
static int fn_send_frame(fn_endpoint *link, size_t bytes) {
#ifdef __APPLE__
    if (fn.payload) {
        const unsigned rows = fn.hdr[3];
        const size_t meta = 32 + 80 * rows, latent = 3072 * rows;
        if (rows < 2 || rows > 16 || bytes != meta + latent || !link->express) return 0;
        unsigned char tag[32];
        CCHmacContext ctx;
        CCHmacInit(&ctx, kCCHmacAlgSHA256, link->key, 32);
        CCHmacUpdate(&ctx, fn.packet, meta);
        CCHmacUpdate(&ctx, fn.payload, latent);
        CCHmacFinal(&ctx, tag);
        struct iovec pieces[3] = {{fn.packet, meta}, {(void *)fn.payload, latent}, {tag, FN_TAG}};
        struct msghdr msg = {.msg_iov = pieces, .msg_iovlen = 3};
        ssize_t n;
        do {
            n = sendmsg(link->fd, &msg, 0);
        } while (n < 0 && errno == EINTR);
        if (fn.row && n==(ssize_t)(bytes+FN_TAG)) {
            double *tx=&fn.row->tx[link-fn.links];
            if (!*tx) *tx=fn_us()-fn.sent;
        }
        return n == (ssize_t)(bytes + FN_TAG) || (n < 0 && (errno == EAGAIN || errno == ENOBUFS));
    }
#endif
    return fn_datagram_send(link, fn.packet, bytes);
}
/* Short fanouts can finish before the dispatch queue has staffed all
 * send tasks. Keep the parallel path for larger trees or clusters. */
static bool fn_send_inline(void) {
    return fn.quick && fn.payload && fn.count<=4 && fn.hdr[3]<=4;
}
static void fn_start(uint32_t il, uint32_t T, uint32_t d, uint32_t k, const ds4_layer_weights *l) {
    if (!T || T > 512 || !d || d > 768 || !k || k > 10 || l->ffn_up_exps->type != DS4_TENSOR_MXFP4 ||
        l->ffn_down_exps->type != DS4_TENSOR_MXFP4 || g_ds4_m5.sqrelu_clamp != 16.f || (++fn.seq) == 0)
        fn_die("shape or quantization");
    uint32_t h[8] = {0x314e5246u, fn.seq, il, T, d, k, DS4_N_EXPERT, DS4_N_FF_EXP};
    memcpy(fn.hdr, h, sizeof(h));
    fn.row = (fn.trace && fn.seq <= FN_TRACES) ? fn_trace + fn.seq - 1 : NULL;
    if (fn.row) {
        uint8_t seen[512] = {0};
        fn.row->layer = il;
        fn.row->rows = T;
        for (uint32_t j = 0; j < T * k; j++) {
            uint32_t id = (uint32_t)fn.ids[j];
            if (id >= DS4_N_EXPERT || id >= 512) fn_die("route");
            if (!seen[id])
                fn.row->uniq++;
            else if (j >= k && j < 2 * k)
                fn.row->common++;
            seen[id] = 1;
        }
    }
    /* Prepare once, reuse exactly the same bytes across all slice nodes. */
    memcpy(fn.packet, h, 32);
    fn.udp = fn.links && T <= 16;
    fn.datagrams += fn.udp;
#ifdef __APPLE__
    if (fn.row && fn.payload) fn.row->host_us = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-3;
#endif
    fn.sent = fn_us();
    if (fn.row && fn.last) fn.row->gap = fn.sent - fn.last;
    for (int i = 0; i < fn.count; i++) {
        const size_t bytes = 32 + T * (d + 2 * k) * 4;
        if (fn.udp) {
#ifdef __APPLE__
            if (fn.parallel && !fn_send_inline()) {
                dispatch_group_async(fn.sends, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                  fn.failed[i] = !fn_send_frame(fn.links + i, bytes);
                });
                continue;
            }
#endif
            if (!fn_send_frame(fn.links + i, bytes)) fn_die("UDP send");
        } else
            fn_io(fn.fd[i], fn.packet, bytes, true);
    }
    if (fn.row) fn.row->send = fn_us() - fn.sent;
}
static float *fn_collect(float *dest) {
    size_t n = (size_t)fn.hdr[3] * fn.hdr[4];
    if (fn.row) fn.row->dispatch = fn_us() - fn.sent;
#ifdef __APPLE__
    if (fn.parallel && fn.udp && !fn_send_inline()) {
        dispatch_group_wait(fn.sends, DISPATCH_TIME_FOREVER);
        for (int i = 0; i < fn.count; ++i)
            if (fn.failed[i]) fn_die("UDP fanout");
    }
#endif
    size_t bytes = 32 + n * 4;
    struct pollfd fds[21];
    for (int i = 0; i < fn.count; i++)
        fds[i] = (struct pollfd){.fd = fn.udp ? fn.links[i].fd : fn.fd[i], .events = POLLIN};
    for (int left = fn.count; left;) {
        double elapsed = fn_us() - fn.sent;
        if (fn.udp && elapsed >= FN_DEADLINE_MS * 1000) fn_die("UDP deadline");
        bool spin = fn.udp && fn.links[0].express && elapsed < (fn.quick && fn.payload ? 4900 : 1350);
        int rc = poll(fds, fn.count, spin ? 0 : (fn.udp ? FN_RETRY_MS : 120000));
        if (!rc && spin) continue;
        if (rc < 0 && errno == EINTR) continue;
        if (!rc && fn.udp) {
            for (int i = 0; i < fn.count; ++i)
                if (fds[i].fd >= 0) {
                    ++fn.retries;
                    if (!fn_send_frame(fn.links + i, 32 + fn.hdr[3] * (fn.hdr[4] + 2 * fn.hdr[5]) * 4)) fn_die("UDP retry");
                }
            continue;
        }
        if (rc <= 0) fn_die("poll");
        for (int i = 0; i < fn.count; i++)
            if (fds[i].revents) {
                if (!(fds[i].revents & POLLIN)) fn_die("link");
                uint8_t *r = fn.responses + i * bytes;
                if (fn.udp) {
                    int len = fn_datagram_recv(fn.links + i);
                    if (len < 0) fn_die("UDP receive");
                    if ((size_t)len != bytes || memcmp(fn.links[i].wire, fn.hdr, 32)) {
                        ++fn.discarded;
                        continue;
                    }
                    if (fn.payload)
                        r = fn.links[i].wire;
                    else
                        memcpy(r, fn.links[i].wire, bytes);
                } else
                    fn_io(fn.fd[i], r, bytes, false);
                if (memcmp(r, fn.hdr, 32)) fn_die("reply identity");
                if (fn.row && i < 4) fn.row->rx[i] = fn_us() - fn.sent;
                fds[i].fd = -1;
                left--;
            }
    }
    double collect = fn_us();
    memcpy(dest, fn.payload ? fn.links[0].wire + 32 : fn.responses + 32, n * 4);
    for (int i = 1; i < fn.count; i++) {
        const unsigned char *buf = fn.payload ? fn.links[i].wire + 32 : fn.responses + i * bytes + 32;
        for (size_t j = 0; j < n; j++) {
            float v;
            memcpy(&v, buf + j * 4, 4);
            dest[j] += v;
        }
    }
    for (size_t j = 0; j < n; j++) {
        uint32_t u;
        memcpy(&u, dest + j, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) fn_die("non-finite partial");
    }
    fn.last = fn_us();
    if (fn.row) {
        fn.row->merge = fn.last - collect;
        fn.row->total = fn.last - fn.sent;
    }
    fn.rows += fn.hdr[3];
    return dest;
}
static float *fn_end(void) {
    return fn_collect(fn.sum);
}
