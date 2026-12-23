/* Fronk owns discovery, authentication, link selection and the node loop.
 * Pass the connected sockets to the launcher over its private socketpair. */
#include "connection.h"
#include "node.h"
#include "sha256.h"
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

int nano_pass_link(int fd, uint64_t id, const char *name) {
    char label[96];
    int n = snprintf(label + 1, sizeof(label) - 1, "%016" PRIx64 " %s", id, name);
    if (n <= 0 || (size_t)n >= sizeof(label) - 1) return -1;
    label[0] = (char)n;
    struct iovec payload = {label, (size_t)n + 1};
    union { struct cmsghdr align; char data[CMSG_SPACE(sizeof(int))]; } buf = {0};
    struct msghdr msg = {0};
    msg.msg_iov = &payload;
    msg.msg_iovlen = 1;
    msg.msg_control = buf.data;
    msg.msg_controllen = sizeof(buf.data);
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof(fd));
    ssize_t sent;
    do { sent = sendmsg(STDIN_FILENO, &msg, 0); } while (sent < 0 && errno == EINTR);
    return sent == n + 1 ? 0 : -1;
}

static int head(const fr_config *cfg) {
    fr_connection *links = calloc(1, sizeof(*links));
    if (!links) return 1;
    int status = connection_run(cfg, links, NULL);
    for (unsigned i = 0; !status && i < links->count; i++) {
        const fr_link *l = &links->links[i];
        if (!l->authenticated || nano_pass_link(l->fd, l->identity.id, l->identity.name))
            status = 1;
    }
    if (connection_close(links)) status = 1;
    free(links);
    return status != 0;
}

int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "head") && strcmp(argv[1], "node"))) return 2;
    fr_config cfg;
    char error[512];
    signal(SIGPIPE, SIG_IGN);
    if (config_load("fronk.conf", &cfg, error, sizeof(error))) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    int status = !strcmp(argv[1], "node") ? node_run(&cfg, 0) : head(&cfg);
    secure_clear(&cfg, sizeof(cfg));
    return status;
}
