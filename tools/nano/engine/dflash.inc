/* Fronk Nano, one local conversation. The drafter does not own any target KV.
 * Wire format is little endian, 5 x 3072 FP16 readouts for each committed row,
 * followed by the anchor's Q8_0 row. Pending replies may span verification. */
#ifdef __APPLE__
#define DF_MAGIC 0x324644u
#define FOREST_MAGIC 0x46524e32u
typedef struct { uint32_t forced,guided,tok[12]; float gap[12]; } df_branch;
typedef struct { uint32_t magic,pos,n,count,us,selection; df_branch branch[16]; } df_result;
_Static_assert(sizeof(df_result)==1688,"DFlash2 conditioned frame");
static struct {
    int fd,mode,wait,policy; unsigned profile;
    ds4_gpu_tensor *taps;
    unsigned char *buf;
    unsigned sent,seqpos[1024],paths,on_time,plain,conditional,recovered,multi,guided_won,max_level,max_won;
    uint64_t selector;
    unsigned seen,issued,ready,stale,matched,added,won,agree,filled;
    uint64_t latency,bytes;
    double stalled,send_us;
    df_result rx,valid;
    float extend,split;
} df;
static void df_close(void) {
    if(!df.fd)return;
    fprintf(stderr,"frdf requests=%u replies=%u usable=%u suffix=%u agree=%u added=%u accepted_extra=%u draft_us=%llu wait_us=%.2f send_us=%.2f bytes=%llu\n",
            df.issued,df.ready,df.matched,df.stale,df.agree,df.added,df.won,
            (unsigned long long)df.latency,df.stalled,df.send_us,(unsigned long long)df.bytes);
    fprintf(stderr,"frforest hints=%u ontime=%u paths=%u plain=%u guided=%u recovered=%u multi=%u guided_won=%u max_level=%u max_won=%u selector_us=%llu\n",
            df.sent,df.on_time,df.paths,df.plain,df.conditional,df.recovered,df.multi,df.guided_won,
            df.max_level,df.max_won,(unsigned long long)df.selector);
    shutdown(df.fd,SHUT_WR);
    struct pollfd sock={.fd=df.fd,.events=POLLIN};
    char buf[512];
    for(int j=0;j<8 && poll(&sock,1,100)>0;j++)if(recv(df.fd,buf,sizeof(buf),0)<=0)break;
    close(df.fd);df.fd=0;
    free(df.buf);df.buf=NULL;
}
static void df_init(void) {
    const char *s=getenv("FRONK_DFLASH_FD");
    if(!s)return;
    df.fd=atoi(s);
    df.mode=atoi(getenv("FRONK_DFLASH_MODE"));
    const char *profile=getenv("FRONK_TWIN_TAPS");
    df.profile=profile?(unsigned)atoi(profile):0;
    if(df.profile>3)fn_die("tap set");
    df.wait=atoi(getenv("FRONK_DFLASH_WAIT"));
    df.policy=atoi(getenv("FRONK_DFLASH_POLICY"));
    df.extend=strtof(getenv("FRONK_DFLASH_EXTEND"),NULL);
    df.split=strtof(getenv("FRONK_DFLASH_SPLIT"),NULL);
    struct timeval deadline={.tv_sec=2};
    if(df.fd<3 || df.mode!=2 || df.wait || df.policy!=1 ||
       setsockopt(df.fd,SOL_SOCKET,SO_SNDTIMEO,&deadline,sizeof(deadline)))fn_die("DFlash config");
    atexit(df_close);
    df.buf=xmalloc(512*30720+3264+16);
    df.taps=ds4_gpu_tensor_alloc(512*30720);
    if(!df.taps)fn_die("DFlash taps");
}
static int df_slot(unsigned il) {
    // Nano has 40 mixers in 44 packed blocks. 1,3,41,43 are standalone FFNs.
    static const unsigned layers[][4]={{5,14,24,34},{2,13,22,32},{0,12,21,31},{1,13,22,32}};
    static const unsigned alt[][4]={{2,13,22,32},{2,12,21,31},{2,14,24,34},{2,10,19,29}};
    const unsigned *indices=df.mode==2?alt[df.profile]:layers[df.mode-1];
    for(int i=0;i<4;i++)if(indices[i]==il)return i;
    return -1;
}
static bool df_copy(ds4_gpu_tensor *src,unsigned t,unsigned slot) {
    return ds4_gpu_tensor_copy_f32_to_f16(df.taps,slot*t*6144,src,0,t*3072);
}
static void df_submit(const ds4_model *m,const ds4_weights *w,unsigned pos,unsigned rows,
                      const unsigned *path,unsigned n,unsigned anchor) {
    if(!df.fd)return;
    double start=fn_us();
    if(df.seen!=pos || n>rows || rows>512 || w->token_embd->type!=DS4_TENSOR_Q8_0)
        fn_die("DFlash context");
    const unsigned hdr[]={DF_MAGIC,pos,n,anchor};
    unsigned char *out=df.buf;
    memcpy(out,hdr,16);out+=16;
    if(n) {
        const unsigned char *tap=ds4_gpu_tensor_contents(df.taps);
        if(!tap)fn_die("DFlash state");
        for(unsigned j=0;j<n;++j) {
            unsigned idx=path?path[j]:j;
            if(idx>=rows)fn_die("DFlash path");
            for(unsigned k=0;k<5;++k,out+=6144)
                memcpy(out,tap+(k*rows+idx)*6144,6144);
        }
    }
    if(anchor!=UINT32_MAX) {
        if(anchor>=262144)fn_die("DFlash anchor");
        memcpy(out,(const uint8_t *)m->map+w->token_embd->abs_offset+(size_t)anchor*3264,3264);
        out+=3264;
        ++df.issued;
    }
    const unsigned char *p=df.buf;
    while(p<out){
        ssize_t a=send(df.fd,p,out-p,0);
        if(a<0 && errno==EINTR)continue;
        if(a<=0)fn_die("DFlash connection");
        p+=a;
    }
    df.seen+=n;
    df.bytes+=out-df.buf;
    df.send_us+=fn_us()-start;
}
static void df_hint(unsigned pos,unsigned n,const int *tok,const unsigned *parents,unsigned other) {
    double start=fn_us();
    if(df.seen!=pos || df.sent>=df.issued || n<2 || n>16 || pos>=1024)
        fn_die("MTP hint ordering");
    uint32_t msg[36]={FOREST_MAGIC,pos,n,other};
    for(unsigned i=0;i<n;++i){msg[4+i]=tok[i];msg[20+i]=parents[i];}
    size_t off=0;
    while(off<sizeof(msg)){
        ssize_t a=send(df.fd,(const char*)msg+off,sizeof(msg)-off,0);
        if(a<0 && errno==EINTR)continue;
        if(a<=0)fn_die("MTP hint send");
        off+=a;
    }
    df.seqpos[df.sent++]=pos;
    df.bytes+=off;
    df.send_us+=fn_us()-start;
}
static void df_receive(unsigned pos) {
    double start=fn_us();
    while(df.ready<df.issued) {
        ssize_t n=recv(df.fd,(unsigned char *)&df.rx+df.filled,sizeof(df.rx)-df.filled,MSG_DONTWAIT);
        if(n<0 && errno==EINTR)continue;
        if(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK)){
            if(!df.wait || df.valid.pos==pos)break;
            int left=df.wait-(int)((fn_us()-start)/1000);
            struct pollfd p={.fd=df.fd,.events=POLLIN};
            if(left<=0 || poll(&p,1,left)<=0)break;
            continue;
        }
        if(n<=0)fn_die("DFlash reply");
        df.filled+=n;
        if(df.filled<sizeof(df.rx))continue;
        if(df.ready>=df.sent || df.rx.magic!=FOREST_MAGIC || (df.rx.n!=8 && df.rx.n!=12) ||
           !df.rx.count || df.rx.count>16 || df.rx.pos!=df.seqpos[df.ready] || df.rx.pos>pos)
            fn_die("DFlash forest sequence");
        for(unsigned b=0;b<df.rx.count;b++){
            const df_branch *p=&df.rx.branch[b];
            if(p->forced>=df.rx.n || p->guided>p->forced || (!b && p->forced))fn_die("DFlash prefix");
            for(unsigned j=0;j<df.rx.n;j++)
                if(p->tok[j]>=262144 || !isfinite(p->gap[j]) || p->gap[j]<0)
                    fn_die("DFlash token");
        }
        df.valid=df.rx;df.filled=0;++df.ready;
        df.latency+=df.valid.us+df.valid.selection;
        df.selector+=df.valid.selection;
        df.paths+=df.valid.count;
    }
    df.stalled+=fn_us()-start;
}
#endif
