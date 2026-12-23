/* Fronk Nano private UDP adapter. One owner per endpoint. Use the same
 * bounded IPv4 datagram routines as plane.c. The trusted launcher provides
 * an ephemeral port and an independent HMAC key per authenticated link. */
#include <poll.h>
#include "net.c"
#ifdef __APPLE__
#include <CommonCrypto/CommonHMAC.h>
#else
#define compress fr_nano_compress
#include "sha256.c"
#undef compress
/* On modern glibc, libdl is part of libc. Linux images without OpenSSL
 * headers or an installed provider still have the portable implementation. */
#if defined(__linux__) && defined(__GLIBC__)
#if __GLIBC_PREREQ(2, 34)
#include <dlfcn.h>
#define FN_NATIVE_MAC 1
struct evp_md_st;
static const struct evp_md_st *(*fn_digest)(void);
static unsigned char *(*fn_mac)(const struct evp_md_st *, const void *, int, const unsigned char *, size_t,
                                unsigned char *, unsigned int *);
#endif
#endif
#endif
enum { FN_UDP_MAX = 61440, FN_TAG = 16, FN_RETRY_MS = 20, FN_DEADLINE_MS = 500 };
typedef struct {
    int fd, express;
    struct sockaddr_in peer;
    unsigned char key[32];
    union {
        unsigned char wire[FN_UDP_MAX];
        uint32_t words[FN_UDP_MAX / 4];
    };
} fn_endpoint;

static int fn_udp_connect(fn_endpoint *e, int connected) {
    if (!connected && connect(e->fd, (struct sockaddr *)&e->peer, sizeof(e->peer))) return 0;
    e->express = 1;
#ifdef FN_NATIVE_MAC
    static void *lib;
    if (!lib) {
        lib = dlopen("libcrypto.so.3", RTLD_LOCAL | RTLD_NOW);
        if (lib) {
            fn_digest = dlsym(lib, "EVP_sha256");
            fn_mac = dlsym(lib, "HMAC");
        }
    }
#endif
    return 1;
}
static int fn_udp_open(fn_endpoint *e, int pipe_fd, int control) {
    unsigned char buf[40];
    socklen_t slen = sizeof(e->peer);
    if (read(pipe_fd, buf, sizeof(buf)) != sizeof(buf)) return 0;
    uint32_t port;
    memcpy(&e->fd, buf, 4);
    memcpy(&port, buf + 4, 4);
    if (e->fd < 3 || !port || port > 65535) return 0;
    /* A paired node already has a connected datagram socket. */
    int connected = !getpeername(e->fd, (struct sockaddr *)&e->peer, &slen);
    if (connected) {
        if (e->peer.sin_family != AF_INET || ntohs(e->peer.sin_port) != port) return 0;
    } else {
        slen = sizeof(e->peer);
        if (getpeername(control, (struct sockaddr *)&e->peer, &slen) || e->peer.sin_family != AF_INET)
            return 0;
        e->peer.sin_port = htons((uint16_t)port);
    }
    memcpy(e->key, buf + 8, 32);
    const char *opt = getenv("FRONK_EXPRESS");
    e->express = 0;
    if (opt && !strcmp(opt, "1")) return fn_udp_connect(e, connected);
    return 1;
}
static void fn_tag(const fn_endpoint *e, const void *buf, size_t n, unsigned char *out) {
    unsigned char tag[32];
#ifdef __APPLE__
    CCHmac(kCCHmacAlgSHA256, e->key, 32, buf, n, tag);
#else
#ifdef FN_NATIVE_MAC
    if (e->express && fn_digest && fn_mac) {
        unsigned len = 0;
        if (!fn_mac(fn_digest(), e->key, 32, buf, n, tag, &len) || len != 32) abort();
    } else
#endif
        if (hmac_sha256(e->key, 32, buf, n, tag))
        abort();
#endif
    memcpy(out, tag, FN_TAG);
}
static int fn_datagram_send(fn_endpoint *e, const void *buf, size_t bytes) {
    if (bytes > FN_UDP_MAX - FN_TAG) return 0;
    memcpy(e->wire, buf, bytes);
    fn_tag(e, e->wire, bytes, e->wire + bytes);
    ssize_t n;
    if (e->express) {
        do {
            n = send(e->fd, e->wire, bytes + FN_TAG, 0);
        } while (n < 0 && errno == EINTR);
    } else
        n = net_udp_send(e->fd, e->wire, bytes + FN_TAG, &e->peer);
    return n == (ssize_t)(bytes + FN_TAG) || (n < 0 && (errno == EAGAIN || errno == ENOBUFS));
}
/* -1 hard error, 0 drop, positive validated length. */
static int fn_datagram_recv(fn_endpoint *e) {
    struct sockaddr_in from;
    ssize_t n = net_udp_recv(e->fd, e->wire, sizeof(e->wire), &from);
    if (n < 0) return (errno == EAGAIN || errno == EWOULDBLOCK || errno == EMSGSIZE) ? 0 : -1;
    if (n < 32 + FN_TAG || from.sin_addr.s_addr != e->peer.sin_addr.s_addr ||
        from.sin_port != e->peer.sin_port)
        return 0;
    unsigned char tag[FN_TAG];
    fn_tag(e, e->wire, n - FN_TAG, tag);
    unsigned diff = 0;
    for (unsigned j = 0; j < FN_TAG; ++j)
        diff |= tag[j] ^ e->wire[n - FN_TAG + j];
    return diff ? 0 : (int)n - FN_TAG;
}

#ifdef FRONK_NANO_WORKER
static struct {
    fn_endpoint ep;
    uint32_t last, expected;
    int body, pending;
    int64_t fast_until;
    size_t cached;
    unsigned char reply[FN_UDP_MAX];
} fn_in;
static int fn_node_open(int fd) {
    const char *s = getenv("FRONK_UDP_CONFIG");
    if (!s) return 1;
    int cfg = atoi(s);
    if (cfg < 3 || !fn_udp_open(&fn_in.ep, cfg, fd)) return 0;
    close(cfg);
    return 1;
}
/* Intercept header/body/reply boundaries only. The original validator and
 * compute code always execute on the original authenticated FP32 frame. */
/* Keep one signed reply for loss recovery. Never modify it on receive.
 * Connected socket, same tag, same retry rules and same peer checks. */
static int mini_reply(void) {
    if (!fn_in.ep.express) return fn_datagram_send(&fn_in.ep, fn_in.reply, fn_in.cached);
    ssize_t n;
    do {
        n = send(fn_in.ep.fd, fn_in.reply, fn_in.cached + FN_TAG, 0);
    } while (n < 0 && errno == EINTR);
    return n == (ssize_t)(fn_in.cached + FN_TAG) || (n < 0 && (errno == EAGAIN || errno == ENOBUFS));
}
static int fn_node_io(int fd, void *buf, size_t size, int writing, unsigned row_bytes) {
    if (!fn_in.ep.fd || size == 1) return -1; /* TCP or startup */
    if (writing) {
        if (!fn_in.pending) return -1;
        if (size > sizeof(fn_in.reply) - FN_TAG) return 0;
        memcpy(fn_in.reply, buf, size);
        fn_in.cached = size;
        fn_in.pending = 0;
        fn_in.last = fn_in.expected;
        if (fn_in.ep.express) fn_tag(&fn_in.ep, fn_in.reply, size, fn_in.reply + size);
        int ok = mini_reply();
        if (fn_in.ep.express) fn_in.fast_until = net_now_ns() + 800000;
        return ok;
    }
    if (fn_in.body) {
        if ((size_t)fn_in.body != size) return 0;
        memcpy(buf, fn_in.ep.wire + 32, size);
        fn_in.body = 0;
        return 1;
    }
    if (size != 32) return -1; /* wide TCP body */
    ++fn_in.expected;
    for (;;) {
        struct pollfd f[2] = {{fd, POLLIN, 0}, {fn_in.ep.fd, POLLIN, 0}};
        int spin = fn_in.ep.express && net_now_ns() < fn_in.fast_until;
        int rc = poll(f, 2, spin ? 0 : 120000);
        if (!rc && spin) continue;
        if (rc < 0 && errno == EINTR) continue;
        if (rc <= 0) return 0;
        if (f[0].revents) return -1;
        int n = fn_datagram_recv(&fn_in.ep);
        if (n < 0) return 0;
        if (!n) continue;
        uint32_t seq, t;
        memcpy(&seq, fn_in.ep.wire + 4, 4);
        memcpy(&t, fn_in.ep.wire + 12, 4);
        if (!t || t > 16 || (unsigned)n != 32 + t * row_bytes) continue;
        if (seq == fn_in.last && fn_in.cached) {
            if (!mini_reply()) return 0;
            continue;
        }
        if (seq != fn_in.expected) continue;
        memcpy(buf, fn_in.ep.wire, 32);
        fn_in.pending = 1;
        fn_in.body = n - 32;
        return 1;
    }
}
#endif
