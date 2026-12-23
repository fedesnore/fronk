/* One publisher per socket. Every request carries the accepted checkpoint,
 * complete tree (including its root) and generation of its parent. */
#define TV_MAGIC 0x33564e46u
#define TV_INIT 1u
#define TV_TREE 2u
#define TV_AHEAD 3u
#define TV_USE 4u
#define TV_STOP 5u
#define TV_ROW (3*3072*4)
#define TV_TAP (3072*2)
#define TV_ROUTE (768*4+10*8)
#define TV_ROWP (TV_ROW+TV_TAP+TV_ROUTE)
typedef struct {
    uint32_t magic,kind,seq,pos,n,parent,base,accepted;
    uint64_t links;
    int32_t tok[16];
} tv_msg;
typedef struct { tv_msg h; uint32_t us,reserved; unsigned char data[16*TV_ROWP]; } tv_reply;
_Static_assert(sizeof(tv_msg)==104 && offsetof(tv_reply,data)==112,"Fronk prefix protocol");
static void tv_require(bool ok,const char *why) { if(!ok)fn_die(why); }
static void tv_deadline(int fd) {
    struct timeval t={.tv_sec=30};
    tv_require(fd>=3 && !setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof(t)) &&
               !setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof(t)),"prefix deadline");
}
static unsigned tv_parent(const tv_msg *a,unsigned j) {
    unsigned code=(unsigned)(a->links>>(4*j))&15;
    return code?code-1:j-1;
}
static unsigned tv_length(const tv_msg *a,unsigned j) {
    unsigned n=1;
    tv_require(j<a->n,"prefix row");
    while(j) { unsigned i=tv_parent(a,j); tv_require(i<j,"prefix ancestor");j=i;++n; }
    return n;
}
static bool tv_same(const tv_msg *s,const tv_msg *a) {
    return s->kind==TV_AHEAD && s->base==a->base && s->pos==a->pos && s->parent==a->parent &&
           s->accepted==a->accepted && s->n==a->n && s->links==a->links &&
           !memcmp(s->tok,a->tok,s->n*sizeof(int32_t));
}
#define TV_FETCH 6u
