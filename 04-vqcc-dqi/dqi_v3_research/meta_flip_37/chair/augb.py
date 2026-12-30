# SPDX-License-Identifier: Apache-2.0
def edit(s):
    def sub(x,y):
        nonlocal s
        assert s.count(x)==1, x
        s=s.replace(x,y)
    def span(x,y,z):
        nonlocal s
        i=s.index(x)
        j=s.index(y,i)
        s=s[:i]+z+s[j:]
    sub('    uint64_t r1_exchanges = 0;', '''    uint64_t bridges[3]={}, joint=0, flat=0, lowered=0, extra_v=0, bad=0;
    uint64_t r1_exchanges = 0;''')
    span('    // Optionally augment B','    // Build RREF of B',r'''    // Two linked rectangles (i,j), (j,k). Include off-diagonal products
    // initially with zero output. They become payable on the first displacement.
    int n_gen=T.R;
    uint16_t gen_u[R_MAX+2], gen_v[R_MAX+2];
    for(int i=0;i<T.R;++i){gen_u[i]=T.u[i];gen_v[i]=T.v[i];}
    if(augment_with_cross_term){
        if(T.R>R_MAX-4 || T.R>124) return 0;
        int n=1+(int)rng.next_u32(2);
        int i=(int)rng.next_u32(T.R);
        for(int p=0;p<n;++p){
            int j=i;
            for(int z=0;z<24;++z){
                int y=(int)rng.next_u32(T.R);
                if(T.u[i]==T.u[y]||T.v[i]==T.v[y]||(z<12&&(T.blk[i]&T.blk[y])))continue;
                bool dup=false;
                for(int l=0;l<n_gen;++l)if(gen_u[l]==T.u[i]&&gen_v[l]==T.v[y])dup=true;
                if(!dup){j=y;break;}
            }
            if(j==i)break;
            gen_u[n_gen]=T.u[i];gen_v[n_gen++]=T.v[j];i=j;
        }
    }

''')
    sub('    for (uint16_t uu = 1; uu < 4096; ++uu) {',r'''    // Exact Gray sweep. One source row changes at every step.
    alignas(64) uint16_t trans[12][144]={},equations[144]={};
    for(int k=0;k<n_perp;++k)for(int b=0;b<12;++b)trans[b][k]=P[k][b];
    unsigned emitted=0;
    for(unsigned step=1;step<4096;++step){
        const unsigned delta=std::countr_zero(step);
        const uint16_t uu=(uint16_t)(step^(step>>1));
        for(int k=0;k<144;++k)equations[k]^=trans[delta][k];''')
    span('            uint16_t row = 0;\n            uint16_t um = uu;', '            while (row) {','            uint16_t row = equations[k];\n')
    span('            for (int f = 0; f < 12; ++f) {\n                if (isp[f])', '    if (novel.empty())',r'''            uint16_t freev[12];int nf=0;
            for(int f=0;f<12;++f)if(!isp[f]){
                uint16_t vv=(uint16_t)(1U<<f);
                for(int a=0;a<nr;++a)if((b2[a]>>f)&1U)vv|=(uint16_t)(1U<<pbit[a]);
                freev[nf++]=vv;
            }
            uint16_t vv=0;
            for(unsigned z=1;z<(1U<<nf);++z){
                vv^=freev[std::countr_zero(z)];
                if(existing_uv.count(((uint32_t)uu<<12)|vv))continue;
                if(std::popcount(z^(z>>1))>1)++st.extra_v;
                // Enumerate all. Keep a bounded uniform reservoir only for dense spaces.
                ++emitted;
                if(novel.size()<512)novel.push_back({uu,vv});
                else{unsigned l=rng.next_u32(emitted);if(l<512)novel[l]={uu,vv};}
            }
        }
    }
''')
    sub('    // Evaluate novel rank-1 generators: check if ANY gives an instant rank drop (matching W in support),',BRIDGE+'\n    // Evaluate novel rank-1 generators: check if ANY gives an instant rank drop (matching W in support),')
    sub('    const int role = tid % 8;', '    const int role=(tid==8 && coord.nx==12)?7:tid%8;')
    sub('int drops = rank1_span_exchange_12x12(cur, rng, st, false);',r'''int was=cur.R;
                    int drops = rank1_span_exchange_12x12(cur, rng, st, tid==8 && was<coord.best_rank.load()+4);
                    if(cur.R>was) coord.try_submit(cur,"augmented_bridge");''')
    sub('        tot.flips += s.flips;',r'''        for(int k=0;k<3;++k)tot.bridges[k]+=s.bridges[k];
        tot.joint+=s.joint;tot.flat+=s.flat;tot.lowered+=s.lowered;tot.bad+=s.bad;tot.extra_v+=s.extra_v;
        tot.flips += s.flips;''')
    sub('    std::cout << "[DONE] target="',r'''    std::cout << "[AUG] one="<<tot.bridges[1]<<" two="<<tot.bridges[2]<<" joint="<<tot.joint
        <<" flat="<<tot.flat<<" lowered="<<tot.lowered<<" extra_v="<<tot.extra_v<<" bad="<<tot.bad<<std::endl;
    if(tot.bad)return 10;
    std::cout << "[DONE] target="''')
    sub('    std::cout << "[SELF-TEST v2] ALL',TEST+'\n    std::cout << "[SELF-TEST v2] ALL')
    return s

BRIDGE=r'''    if(augment_with_cross_term && n_gen>T.R){
        // H maps the added rank-one columns back to the expanded basis.
        // Add up to two flat relations times independently chosen output words.
        struct Rel {
            uint64_t l,h;
            int idx,m;
            bool has(int j)const{return j<64?((l>>j)&1):((h>>(j-64))&1);}
        };
        std::vector<Rel> rel;rel.reserve(32);
        for(size_t j=0;j<novel.size();++j){
            Vec144 x=pack_r1(novel[j].u,novel[j].v);
            Rel d{0,0,(int)j,0};
            for(int p=0;p<dim;++p){
                int c=piv_col[p];
                if((x.w[c>>6]>>(c&63))&1ULL){
                    for(int e=0;e<3;++e)x.w[e]^=rref[p].w[e];
                    d.l^=comb_lo[p];d.h^=comb_hi[p];
                }
            }
            if(x.w[0]||x.w[1]||x.w[2]){++st.bad;continue;}
            for(int i=T.R;i<n_gen;++i)if(d.has(i))d.m|=1<<(i-T.R);
            if(!d.m||std::popcount(d.l)+std::popcount(d.h)<=std::popcount((unsigned)d.m))continue;
            rel.push_back(d);
        }
        if(!rel.empty()){
            // A sample of relations, all exact choices of cancelling output words
            // for each sampled singleton/pair. Each class sees a, b or a XOR b.
            int lim=std::min(12,(int)rel.size());
            for(int j=0;j<lim;++j)std::swap(rel[j],rel[j+rng.next_u32((uint32_t)rel.size()-j)]);
            bool wide=(n_gen==T.R+2 && rng.next_u32(4)!=0);
            int score=-1000000,ia=-1,ib=-1,expected=-1,paid=0;
            TW alpha=0,beta=0;
            for(int i=0;i<lim;++i)for(int j=-1;j<i;++j){
                const Rel &a=rel[i];const Rel b=j<0?Rel{0,0,-1,0}:rel[j];
                uint8_t c[R_MAX+2]; int active[R_MAX+2],na=0;
                struct Value{TW w;int n;};
                Value hist[4][R_MAX+3]={};int len[4]={};
                for(int l=0;l<n_gen;++l){
                    int g=(int)a.has(l)+2*(int)b.has(l);c[l]=(uint8_t)g;
                    if(!g)continue;
                    active[na++]=l;
                    TW w=l<T.R?T.w[l]:0;
                    int u=0;
                    while(u<len[g]&&hist[g][u].w!=w)++u;
                    if(u==len[g])hist[g][len[g]++]={w,0};
                    ++hist[g][u].n;
                }
                auto test=[&](TW x,TW y){
                    if(!x||(j>=0&&!y))return;
                    TW z[4]={0,x,y,(TW)(x^y)};
                    int cancel=0,aux=0;
                    for(int g=1;g<=3;++g)for(int k=0;k<len[g];++k)if(hist[g][k].w==z[g])cancel+=hist[g][k].n;
                    for(int p=T.R;p<n_gen;++p)aux+=z[c[p]]!=0;
                    int nr=T.R+na-cancel+1+(j>=0);
                    // Active rows replace only the original touched rows.
                    for(int l=0;l<na;++l)if(active[l]<T.R)--nr;
                    if(nr>T.R+2||nr>R_MAX)return;
                    int outside=std::popcount((unsigned)(a.m|b.m));
                    int merit=10000*(T.R-nr)+40*(j>=0)+28*outside+5*na+3*aux+(int)rng.next_u32(90);
                    if(wide && outside==2 && nr==T.R+2)merit+=13000;
                    if(merit>score){score=merit;ia=i;ib=j;alpha=x;beta=y;expected=nr;paid=outside;}
                };
                if(j<0){
                    for(int k=0;k<len[1];++k)test(hist[1][k].w,0);
                }else{
                    for(int x=1;x<4;++x)for(int y=x+1;y<4;++y)
                        for(int l=0;l<len[x];++l)for(int q=0;q<len[y];++q){
                            TW z[4]={};z[x]=hist[x][l].w;z[y]=hist[y][q].w;z[x^y]=z[x]^z[y];
                            test(z[1],z[2]);
                        }
                }
            }
            if(ia>=0){
                auto next=T;
                const Rel a=rel[ia],b=ib<0?Rel{0,0,-1,0}:rel[ib];
                uint16_t mix=0;
                for(int l=0;l<T.R;++l)if(a.has(l)||b.has(l))mix|=T.blk[l];
                auto shift=[&](int l)->TW{return (a.has(l)?alpha:0)^(b.has(l)?beta:0);};
                // Compact all zero words before charging the new columns.
                int wptr=0;
                for(int l=0;l<T.R;++l){
                    TW w=T.w[l]^shift(l);if(!w)continue;
                    next.u[wptr]=T.u[l];next.v[wptr]=T.v[l];next.w[wptr]=w;
                    next.uid[wptr]=T.uid[l];next.blk[wptr]=shift(l)?mix:T.blk[l];++wptr;
                }
                auto push=[&](uint16_t l,uint16_t r,TW w){
                    if(!w||wptr>=R_MAX)return;
                    next.u[wptr]=l;next.v[wptr]=r;next.w[wptr]=w;
                    next.uid[wptr]=next.next_uid++;next.blk[wptr]=mix;++wptr;
                };
                for(int l=T.R;l<n_gen;++l)push(gen_u[l],gen_v[l],shift(l));
                push(novel[a.idx].u,novel[a.idx].v,alpha);
                if(ib>=0)push(novel[b.idx].u,novel[b.idx].v,beta);
                if(wptr!=expected){++st.bad;return 0;}
                next.R=wptr;next.touch_count=next.touch_head=0;
                next.rebuild_eq();
                for(int l=wptr-1;l>=0&&l>=wptr-4;--l)next.mark_touched(l);
                if(!next.verify_invariants()||next.eval_table()!=T.eval_table()){++st.bad;return 0;}
                ++st.bridges[paid];st.joint+=(ib>=0);st.flat+=(expected==T.R);st.lowered+=(expected<T.R);
                int old=T.R;T=next; ++st.r1_exchanges;
                if(old>T.R)st.r1_drops+=(uint64_t)(old-T.R);
                return std::max(0,old-T.R);
            }
        }
    }
'''
TEST=r'''    {
        Rng test_rng(478);
        WorkerStats st;
        TensorGF2<uint16_t,uint16_t,uint16_t,64> row;
        row.nx=row.ny=row.nz=12;
        for(int p=0;p<3;++p)row.add_term(1,1u<<p,1u<<p);
        auto ref=row.eval_table();
        rank1_span_exchange_12x12(row,test_rng,st,false);
        if(st.extra_v!=4||st.r1_exchanges!=1||row.eval_table()!=ref||!row.verify_invariants())return 11;
        for(int trial=0;trial<256;++trial){
            TensorGF2<uint16_t,uint16_t,uint32_t,128> z;
            z.nx=z.ny=12; z.nz=24;
            for(int i=0;i<60+(trial%9);++i)
                z.add_term(1+test_rng.next_u32(4095),1+test_rng.next_u32(4095),
                           trial%4==0?1+test_rng.next_u32(3):1+test_rng.next_u32(16777215));
            z.detect_initial_blocks();
            auto before=z.eval_table();
            rank1_span_exchange_12x12(z,test_rng,st,true);
            if(z.eval_table()!=before||!z.verify_invariants())return 12;
        }
        std::cout<<"  [AUGTEST] kernel=4/4 one="<<st.bridges[1]<<" two="<<st.bridges[2]<<" joint="<<st.joint
            <<" flat="<<st.flat<<" lower="<<st.lowered<<" bad="<<st.bad<<std::endl;
        if(!st.bridges[1]||!st.bridges[2]||!st.joint||st.bad)return 13;
    }
'''
