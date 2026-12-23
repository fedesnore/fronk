#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
extern int fr_next_early(ds4_gpu_tensor *,ds4_gpu_tensor *,const ds4_gpu_tensor *,const ds4_gpu_tensor *,
                          const void *,uint64_t,const uint64_t *,const float *,uint32_t,unsigned);
extern int fr_next_scale(ds4_gpu_tensor *,const ds4_gpu_tensor *,const void *,uint64_t,uint64_t,uint64_t,float,uint32_t);
extern int fr_next_return(ds4_gpu_tensor **,const ds4_gpu_tensor *,const ds4_gpu_tensor *,const ds4_gpu_tensor *,
                          const ds4_gpu_tensor *,uint32_t,unsigned);
typedef struct {
    ds4_gpu_tensor *matrix[2];
    float coeff[8];
    uint64_t off[10];
    unsigned count[2],seen[5],last_mask[5],refresh[5],sample_id[5];
    double slack[5];
} fr_next_link;
static struct {
    const void *map;
    unsigned mode,audit,calls,scheduled,skipped,rows,run[2],adaptive,complete,observed;
    fr_next_link link[44];
    ds4_gpu_tensor *early,*base,*scale,*control,*candidate;
    unsigned nr,at,audit_index[160],samples[8];
    double worst[8];
} nx;
static void fr_next_free(void){
    if(!nx.mode)return;
    fprintf(stderr,"frnext mode=%u calls=%u pairs=%u rows=%u router=%u gdp=%u skipped=%u\n",
            nx.mode,nx.calls,nx.scheduled,nx.rows,nx.run[0],nx.run[1],nx.skipped);
    for(unsigned i=0;i<44;i++)for(unsigned j=0;j<2;j++)
        if(nx.link[i].matrix[j])ds4_gpu_tensor_free(nx.link[i].matrix[j]);
    if(nx.adaptive || fn.trace)
        fprintf(stderr,"frnextwindows complete=%u observed=%u adaptive=%u\n",nx.complete,nx.observed,nx.adaptive);
    if(nx.audit){
        for(unsigned j=0;j<8;j++)fprintf(stderr,"frnextcheck %u %u %.9g\n",j,nx.samples[j],nx.worst[j]);
        ds4_gpu_tensor_free(nx.control);ds4_gpu_tensor_free(nx.candidate);
    }
    ds4_gpu_tensor_free(nx.early);ds4_gpu_tensor_free(nx.base);ds4_gpu_tensor_free(nx.scale);
    memset(&nx,0,sizeof(nx));
}
static ds4_gpu_tensor *fr_next_alloc(size_t count){
    ds4_gpu_tensor *p=ds4_gpu_tensor_alloc(count*4);
    if(!p||!ds4_gpu_tensor_contents(p))fn_die("next layer storage");
    return p;
}
static void fr_next_init(const ds4_model *m,const ds4_weights *w){
    if(nx.map==m->map)return;
    if(nx.map)fn_die("next layer model changed");
    nx.map=m->map;
    const char *opt=getenv("FRONK_NEXT");
    if(!opt||!strcmp(opt,"off"))return;
    if(!strcmp(opt,"route"))nx.mode=1;
    else if(!strcmp(opt,"gdp"))nx.mode=2;
    else if(!strcmp(opt,"both"))nx.mode=3;
    else if(!strcmp(opt,"auto")){nx.mode=3;nx.adaptive=1;fn_next_meter=true;}
    else fn_die("next layer mode");
    nx.audit=getenv("FRONK_NEXT_AUDIT")!=NULL;
    if(!fn.direct||fn.ahead||fn.pipeline||fn.serial||!fn.hot||tv.fd||
       g_ds4_m5.n_blocks!=44 || DS4_N_EMBD!=3072 || g_ds4_m5.wide_residual_count!=3 ||
       g_ds4_m5.expert_latent_dim!=768 || DS4_N_EXPERT!=512 || DS4_N_EXPERT_USED!=10)
        fn_die("next layer needs Nano, direct hot mode, no twin");
    const double t=fn_us();
    nx.early=fr_next_alloc(3072*32);
    nx.base=fr_next_alloc(19808*16);
    nx.scale=fr_next_alloc(32);
    if(nx.audit){
        nx.control=fr_next_alloc(20*16*19808);
        nx.candidate=fr_next_alloc(20*16*19808);
    }
    if(atexit(fr_next_free))fn_die("next layer cleanup");
    float *P=xmalloc(3072*768*4),*tile=xmalloc(3072*1024*4);
    unsigned pairs=0;uint64_t payload=0;
    for(unsigned i=1;i<44;i++){
        if(!ds4_m5_is_moe(i-1)||!ds4_m5_is_moe(i)||!ds4_m5_is_gdp(i))continue;
        const ds4_layer_weights *prev=w->layer+i-1,*l=w->layer+i;
        const ds4_tensor *proj[]={l->ffn_gate_inp,l->m5_moe_down_proj,l->m5_gdp_q,l->m5_gdp_k,l->m5_gdp_v,
                                 l->m5_gdp_decay,l->m5_gdp_beta,l->m5_gdp_gate};
        const unsigned H[]={512,768,3072,9216,4608,24,72,1536};
        const ds4_tensor *gain[]={l->m5_moe_sc_norm,l->attn_norm};
        const ds4_tensor *read[]={l->m5_moe_sc_read,l->m5_attn_read};
        fr_next_link *b=&nx.link[i];
        const float *wr=qwen4_ref_f32(m,prev->m5_ffn_write),*keep=qwen4_ref_f32(m,prev->m5_ffn_retain);
        if(prev->m5_moe_up_proj->type!=DS4_TENSOR_Q8_0 || prev->m5_moe_up_proj->dim[0]!=768 ||
           prev->m5_moe_up_proj->dim[1]!=3072)fn_die("next layer output projection");
        for(unsigned j=0;j<3072;j++)qwen4_ref_row(m,prev->m5_moe_up_proj,j,P+j*768);
        for(unsigned j=0;j<8;j++){
            if(!proj[j] || proj[j]->dim[0]!=3072 || proj[j]->dim[1]!=H[j] ||
               proj[j]->type!=(j?DS4_TENSOR_Q8_0:DS4_TENSOR_F32))fn_die("next layer dimensions");
            b->off[2+j]=proj[j]->abs_offset;
        }
        for(unsigned ch=0;ch<2;ch++){
            b->off[ch]=gain[ch]->abs_offset;
            const float *rd=qwen4_ref_f32(m,read[ch]),*norm=qwen4_ref_f32(m,gain[ch]);
            float *a=b->coeff+ch*4;
            for(unsigned k=0;k<3;k++){
                float r=m5_sigmoidf(rd[k]);
                a[k]=r*(1-g_ds4_m5.wide_residual_max_forget*m5_sigmoidf(-keep[k]));
                a[3]+=r*2*m5_sigmoidf(wr[k]);
            }
            if(!(nx.mode&(1u<<ch)))continue;
            unsigned n=ch?18528:1280;
            b->matrix[ch]=fr_next_alloc(n*768);
            payload+=n*768*4;
            float *mat=ds4_gpu_tensor_contents(b->matrix[ch]);
            unsigned dst=0;
            for(unsigned j=ch?2:0;j<(ch?8u:2u);j++){
                for(unsigned pos=0;pos<H[j];pos+=1024){
                    unsigned count=H[j]-pos<1024?H[j]-pos:1024;
                    for(unsigned k=0;k<count;k++){
                        float *v=tile+3072*k;
                        qwen4_ref_row(m,proj[j],pos+k,v);
                        for(unsigned u=0;u<3072;u++)v[u]*=norm[u];
                    }
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,count,768,3072,a[3],
                                tile,3072,P,768,0,mat+dst*768,768);
                    dst+=count;
                }
            }
            if(dst!=n)fn_die("next layer matrix length");
        }
        pairs++;
    }
    free(P);free(tile);
    if(pairs!=20)fn_die("next layer topology");
    fprintf(stderr,"frnextinit mode=%u links=%u bytes=%llu setup_ms=%.3f\n",nx.mode,pairs,
           (unsigned long long)payload,(fn_us()-t)/1000);
}
// Observe the end of the actual mixer command buffer and the collector.
// A covered projection need not be free: it may contend with the DMA/CPU.
// Recalibrate on ordinary passes and retreat promptly on a missed deadline.
static void fr_next_observe(const fn_trace_row *r){
    if(!nx.mode || !r || !r->host_us || r->gpu_end<=r->gpu_begin || r->layer>=43 ||
       r->rows<2 || r->rows>16)return;
    fr_next_link *b=&nx.link[r->layer+1];
    if(!b->matrix[0] && !b->matrix[1])return;
    unsigned t=r->rows<=4?r->rows:0;
    if(b->sample_id[t]!=fn.seq)return;
    b->sample_id[t]=0;
    double gap=r->total-(r->gpu_end-r->host_us);
    if(b->last_mask[t]){
        nx.observed++;
        nx.complete+=gap>0;
        if(gap<0)b->slack[t]*=.45;
    }else{
        double bound=fmax(-250,fmin(1750,gap));
        b->slack[t]=b->seen[t] ? .55*b->slack[t]+.45*bound : bound;
        b->seen[t]++;
    }
}
static unsigned fr_next_start(ds4_m5_gpu_graph *g,const ds4_model *m,unsigned i,unsigned t){
    if(i>=44)return 0;
    fr_next_link *b=&nx.link[i];
    if(!b->matrix[0]&&!b->matrix[1])return 0;
    unsigned mask=nx.mode;
    unsigned slot=t<=4?t:0;
    if(nx.adaptive){
        // 8-th ordinary sample calibrates the signal without feedback bias.
        mask=0;
        if(slot && b->seen[slot]>=3 && (++b->refresh[slot]%8)){
            double free_us=b->slack[slot];
            if(free_us>120.0)mask=1;
            if(free_us>(t==2?540.0:690.0))mask=3;
        }
    }
    b->last_mask[slot]=mask;
    b->sample_id[slot]=fn.seq;
    if(!mask){nx.skipped++;return 0;}
    if(!fr_next_early(nx.early,nx.base,g->R,g->u_sh,m->map,m->size,b->off,b->coeff,t,mask))
        fn_die("next layer early dispatch");
    nx.scheduled++;nx.rows+=t;
    return mask;
}
static const unsigned nx_height[]={512,768,3072,9216,4608,24,72,1536};
static bool fr_next_compare(ds4_m5_gpu_graph *g,const ds4_model *m,const ds4_layer_weights *l,ds4_gpu_tensor **out,
                            unsigned t,unsigned ch){
    const ds4_tensor *p[]={l->ffn_gate_inp,l->m5_moe_down_proj,l->m5_gdp_q,l->m5_gdp_k,l->m5_gdp_v,
                          l->m5_gdp_decay,l->m5_gdp_beta,l->m5_gdp_gate};
    ds4_gpu_tensor *x=ch?g->normed:g->rx;
    if(!ch&&!ds4_gpu_m5_wr_read_rms_tensor(x,g->R,m->map,m->size,
                    l->m5_moe_sc_read->abs_offset,l->m5_moe_sc_norm->abs_offset,t,3072,3,DS4_RMS_EPS))return false;
    for(unsigned j=ch?2:0;j<(ch?8u:2u);j++){
        uint64_t bytes=(uint64_t)t*nx_height[j]*4;
        if(nx.at+bytes>20ull*16*19808*4 || nx.nr>=160)fn_die("projection audit capacity");
        ds4_gpu_tensor *dst=ds4_gpu_tensor_view(nx.control,nx.at,bytes);
        bool ok=dst&&m5_graph_dense_mm(dst,m,p[j],x,t)&&
                ds4_gpu_tensor_copy(nx.candidate,nx.at,out[ch?j-2:j],0,bytes);
        if(dst)ds4_gpu_tensor_free(dst);
        if(!ok)return false;
        nx.audit_index[nx.nr++]=j;
        nx.at+=bytes;
    }
    return true;
}
static void fr_next_error(unsigned t){
    const float *ref=ds4_gpu_tensor_contents(nx.control),*test=ds4_gpu_tensor_contents(nx.candidate);
    for(unsigned k=0;k<nx.nr;k++){
        unsigned j=nx.audit_index[k];
        for(unsigned r=0;r<t;r++){
            double num=0,den=0;
            for(unsigned h=0;h<nx_height[j];h++){
                uint32_t bits;memcpy(&bits,test,4);
                if((bits&0x7f800000u)==0x7f800000u)fn_die("nonfinite audit input");
                double a=*ref++,b=*test++,e=b-a;
                num+=e*e;den+=a*a;
            }
            double rel=sqrt(num/(den+1.e-30));
            if(rel>nx.worst[j])nx.worst[j]=rel;
            nx.samples[j]++;
            if(rel>0.0001)fn_die("projection audit relative L2");
        }
    }
    nx.nr=0;nx.at=0;
}
static bool fr_next_finish(ds4_m5_gpu_graph *g,const ds4_model *m,const ds4_layer_weights *l,
                           unsigned i,unsigned t,unsigned ch){
    fr_next_link *b=&nx.link[i];
    ds4_gpu_tensor *r[]={g->router_logits,g->latent};
    ds4_gpu_tensor *d[]={g->q_buf,g->k_buf,g->v_buf,g->dec_buf,g->beta_buf,g->gate_buf};
    if(!ch || !(nx.mode&1)) {
        if(!fr_next_scale(nx.scale,g->R,m->map,m->size,l->m5_moe_sc_read->abs_offset,
                          l->m5_attn_read->abs_offset,DS4_RMS_EPS,t))return false;
    }
    ++nx.run[ch];++b->count[ch];
    return fr_next_return(ch?d:r,g->routed_norm,b->matrix[ch],nx.base,nx.scale,t,ch)
           && (!nx.audit||fr_next_compare(g,m,l,ch?d:r,t,ch));
}
#endif
