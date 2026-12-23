/* Private session, strict FIFO. One tentative ticket per active target tree.
 * Superseded tickets are drained before reuse. Only the M4 controls UDP. */
static struct {
    int fd,mode;
    int pending[32];
    unsigned replayed,waiting;
    bool replay;
    double replay_us;
    unsigned seq,step,last,accepted,forecasts,hits,ready,early,jobs,used,fetches;
    unsigned anchor,depth,starts,copied,audited;
    double send_us,stall,elapsed,overrun,start,finish,issue,available,early_us,wcost;
    bool idle,promote,prepared,remote,own,queued;
    tv_msg live,planned;
    tv_reply reply;
    unsigned fill;
    const unsigned char *residual;
    dispatch_group_t work;
    float sum[16*768],active_sum[16*768];
} tv;
static void tv_publish(tv_msg *m) {
    double t=fn_us();
    m->magic=TV_MAGIC;m->seq=++tv.seq;
    fn_io(tv.fd,m,sizeof(*m),true);
    tv.send_us+=fn_us()-t;
}
static void tv_shutdown(void) {
    if(!tv.fd)return;
    tv_msg m={.kind=TV_STOP};tv_publish(&m);
    fprintf(stderr,"frcatch tokens=%u replay_us=%.0f\n",tv.replayed,tv.replay_us);
    fprintf(stderr,"frtwin steps=%u forecast=%u before_end=%u anchors=%u matched=%u reused=%u audits=%u fetches=%u jobs=%u saved=%u stall_us=%.0f publish_us=%.0f early_us=%.0f compute_us=%.0f worker_us=%.0f tail_us=%.0f\n",
         tv.step,tv.forecasts,tv.early,tv.anchor,tv.hits,tv.copied,tv.audited,tv.fetches,tv.jobs,tv.used,
         tv.stall,tv.send_us,tv.early_us,tv.elapsed,tv.wcost,tv.overrun);
    shutdown(tv.fd,SHUT_WR);
    close(tv.fd);tv.fd=0;
}
static void tv_boot(void) {
    const char *s=getenv("FRONK_TWIN_FD");
    if(!s)return;
    tv.fd=atoi(s);tv_deadline(tv.fd);
    tv.mode=atoi(getenv("FRONK_TWIN_MODE"));
    tv.idle=atoi(getenv("FRONK_TWIN_IDLE"))!=0;
    tv.depth=atoi(getenv("FRONK_TWIN_ROWS"));
    tv_require(tv.mode>=1 && tv.mode<=4 && tv.depth>=2 && tv.depth<=4 && df.fd &&
      fn.direct && fn.gdp && fn.relay && !fn.pipeline && !fn.ahead && fn.links,"prefix settings");
    tv.work=dispatch_group_create();
    atexit(tv_shutdown);
}
static void tv_prefill(const int *ids,unsigned pos,unsigned t) {
    tv_require(t<=64 && t && pos+t<=1024,"prefix prefill");
    tv_msg m={.kind=TV_INIT,.pos=pos,.n=t};
    tv_publish(&m);
    fn_io(tv.fd,(void*)ids,4*t,true);
}
static bool tv_pull(const tv_msg *a,bool block) {
    const unsigned size=offsetof(tv_reply,data)+a->n*(a->kind==TV_AHEAD?TV_ROWP:TV_ROW+TV_TAP);
    tv_require(a->n<=16 && size<=sizeof(tv.reply) && tv.fill<=size,"prefix receive size");
    while(tv.fill<size) {
        ssize_t got=recv(tv.fd,(char*)&tv.reply+tv.fill,size-tv.fill,block?0:MSG_DONTWAIT);
        if(got<0 && errno==EINTR)continue;
        if(!block && got<0 && (errno==EAGAIN || errno==EWOULDBLOCK))return false;
        tv_require(got>0,"prefix receive");
        tv.fill+=(unsigned)got;
    }
    tv_require(!memcmp(&tv.reply.h,a,sizeof(*a)),"prefix identity");
    if(!tv.available)tv.available=fn_us();
    return true;
}
static void tv_next(unsigned pos,unsigned t,const int *tok,uint64_t links) {
    double start=fn_us();
    tv_msg m={.kind=TV_TREE,.pos=pos,.n=t,.parent=tv.last,.accepted=tv.accepted,
              .base=tv.live.seq,.links=links};
    memcpy(m.tok,tok,t*4);
    tv.remote=tv.promote=tv.prepared=false;
    tv.residual=NULL;
    if(tv.planned.seq) {
        bool ok=tv_pull(&tv.planned,false);
        tv.ready+=ok;
        if(!ok)tv_pull(&tv.planned,true);
        tv.elapsed+=tv.reply.us;
        tv.anchor+=tv.planned.pos==pos && tv.planned.parent==tv.last && tv.planned.tok[0]==tok[0];
        if(tv_same(&tv.planned,&m)) {
            ++tv.hits;tv.promote=true;
            m.kind=TV_USE;
            tv.residual=tv.reply.data+TV_ROUTE*t;
            if(tv.mode!=1) {tv.remote=true;tv.own=tv.mode==2;++tv.copied;}
            if(tv.queued) {
                memcpy(tv.active_sum,tv.sum,3072*t);
                tv.prepared=true;
                ++tv.used;
            }
        }
    }
    if(!tv.promote && tv.own)m.kind=TV_FETCH;
    if(tv.mode==3 && !tv.promote)m.kind=TV_FETCH;
    tv_publish(&m);
    tv.fill=0;tv.available=0;
    if(m.kind==TV_FETCH) {
        tv_pull(&m,true);++tv.fetches;
        tv.residual=tv.reply.data;tv.remote=true;
        tv.available=0;tv.fill=0;
    }
    tv.queued=false;tv.live=m;tv.planned=(tv_msg){0};
    ++tv.step;
    tv.start=fn_us();
    tv.stall+=tv.start-start;
    if(fn.trace)fprintf(stderr,"frjoin %u %u %d %d %d %.0f\n",pos,t,tv.promote,tv.remote,tv.prepared,tv.start-start);
}
static void tv_install(ds4_m5_gpu_graph *g,unsigned t) {
    tv_require(tv.residual && t==tv.live.n && t<=16,"prefix resume");
    size_t bytes=t*TV_ROW;
    const float *v=(const float*)tv.residual;
    for(unsigned i=0;i<bytes/4;i++)tv_require(isfinite(v[i]),"bad prefix value");
    tv_require(ds4_gpu_tensor_write(g->R,0,v,bytes) &&
           ds4_gpu_tensor_write(df.taps,0,tv.residual+bytes,t*TV_TAP),"prefix write");
}
static void tv_forecast(unsigned pos,unsigned il) {
    if(tv.planned.seq) {
        if(!tv.available && il>=24)tv_pull(&tv.planned,false);
        return;
    }
    if(tv.mode==3 || !df.sent || df.sent!=df.ready+1 || df.filled || pos+tv.depth+1>=1024)return;
    df_result peek;
    ssize_t n=recv(df.fd,&peek,sizeof(peek),MSG_DONTWAIT|MSG_PEEK);
    if(n!=sizeof(peek))return;
    tv_require(peek.magic==FOREST_MAGIC && peek.pos==pos && (peek.n==8||peek.n==12) &&
        peek.count>=1 && peek.count<=16 && !peek.branch[0].forced,"prefix prediction");
    const df_branch *p=peek.branch;
    const tv_msg *a=&tv.live;
    unsigned parent=0,len=1;
    for(unsigned i=1;i<a->n && len<=peek.n;i++){
        if(tv_parent(a,i)==parent && (unsigned)a->tok[i]==p->tok[len-1]) {parent=i;++len;}
    }
    if(len-1+tv.depth>peek.n || pos+len+tv.depth>1024)return;
    tv_msg req={.kind=TV_AHEAD,.base=a->seq,.pos=pos+len,.n=tv.depth,.accepted=len,.parent=parent};
    for(unsigned j=0;j<req.n;j++) {
        tv_require(p->tok[len-1+j]<262144,"proposal bounds");
        req.tok[j]=p->tok[len-1+j];
    }
    tv.issue=fn_us();tv_publish(&req);tv.planned=req;
    ++tv.forecasts;
}
static void tv_idle_work(const ds4_weights *w) {
    if(!tv.planned.seq || !tv_pull(&tv.planned,false))return;
    if(!tv.idle)return;
    tv_require(!fn.collecting && !fn.payload && !tv.queued,"idle ownership");
    tv.queued=true;++tv.jobs;
    const unsigned n=tv.planned.n;
    dispatch_group_async(tv.work,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
        double start=fn_us();
        fn_prepare(n,10,768);
        memcpy(fn.ids,tv.reply.data,n*TV_ROUTE);
        for(unsigned j=0;j<n*10;j++){
            tv_require((unsigned)fn.ids[j]<512 && isfinite(fn.weights[j]) && fn.weights[j]>=0,"idle route");
            for(unsigned k=j-j%10;k<j;k++)tv_require(fn.ids[j]!=fn.ids[k],"duplicate idle route");
        }
        for(unsigned k=0;k<n*768;k++)tv_require(isfinite(fn.latent[k]),"idle latent");
        fn_start(5,n,768,10,&w->layer[5]);
        fn_collect(tv.sum);
        tv.finish=fn_us();tv.wcost+=tv.finish-start;
    });
}
static void tv_join_work(void) {
    double end=fn_us();
    if(tv.queued){
        dispatch_group_wait(tv.work,DISPATCH_TIME_FOREVER);
        if(tv.finish>end)tv.overrun+=tv.finish-end;
    }
    if(!tv.planned.seq)return;
    if(tv.available && tv.available<=end){tv.early++;tv.early_us+=end-tv.available;}
    if(fn.trace)fprintf(stderr,"frflight %u %u %.0f %.0f %.0f %d %.0f\n",tv.live.pos,tv.planned.pos,
        tv.issue-tv.start,tv.available?tv.available-tv.start:-1.,end-tv.start,tv.queued,
        tv.queued?tv.finish-end:0.);
}
