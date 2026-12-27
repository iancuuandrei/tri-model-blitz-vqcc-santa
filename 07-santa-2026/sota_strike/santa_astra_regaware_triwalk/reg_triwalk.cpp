// C++20. Arithmetic hypergraph and emitter included from the Apache-2.0
// goodpjw2008 triwalk engine. All changes live here, in pack.hpp and cuts.hpp.
#include "raw_io.hpp"
struct RegWalk:RawSolver{
    using RawSolver::RawSolver;
    ll probes=0,proposed=0,accepted=0,paired=0,pairedAcc=0,downhill=0,high[3]={},shorts=0,peakdrop=0;
    int firstBest=INT_MAX,minRaw=INT_MAX,minOver=INT_MAX;
    string prefix;
    bool trace=false;
    int degree[MV]{}, first[MV]{}, nd=0;Slot pivot[MV];
    void update(){
        memset(degree,0,sizeof degree);nd=0;
        for(int i=p.n-1;i>=0;--i){
            int x=p.q[i]; auto [a,b,o]=p.r[x];
            ++degree[a];first[a]=i;
            if(a!=b){++degree[b];first[b]=i;}
            if((removable(a)&&a!=one)||(removable(b)&&b!=one))pivot[nd++]=x;
        }
    }
    // Recursive warm topological splice. Removed slots are blocked until
    // this transaction is either rolled back or committed in full.
    unsigned char state[MV]; // 0 unknown, 1 visiting, 2 scheduled, 3 evicted
    int calls;
    bool visit(int x){
        if(state[x])return state[x]==2;
        if(++calls>1800)return false;
        state[x]=1;
        auto d=p.r[x];
        if(d.op&&visit(d.a)&&visit(d.b)){p.q[p.n++]=x;state[x]=2;return true;}
        if(x==one){
            int a=startSlots[0];p.r[x]={(Slot)a,(Slot)a,'/'};p.q[p.n++]=x;state[x]=2;return true;
        }
        int sz=inc[x].size(),off=rng(sz);
        for(int j=0;j<sz;++j){
            int t=inc[x][(j+off)%sz];if(!derives(t,x))continue;
            auto r=recipe(t,x);if(r==d)continue;
            if(visit(r.a)&&visit(r.b)){
                p.r[x]=r;p.q[p.n++]=x;state[x]=2;return true;
            }
        }
        state[x]=0;return false;
    }
    bool trim(){
        bool work[MV]={};int ptr=p.n;
        for(int i=p.n-1;i>=0;--i){
            int x=p.q[i];if(!work[x]&&!isT[x])continue;
            auto r=p.r[x];work[x]=work[r.a]=work[r.b]=true;
            p.q[--ptr]=x;
        }
        p.n-=ptr;if(ptr)memmove(p.q,p.q+ptr,p.n*sizeof(Slot));
        for(int i=0;i<nal;++i)if(isT[al[i]]&&!isS[al[i]]&&!work[al[i]])return false;
        return true;
    }
#include "fallback.inc"
    bool warm(const Plan& old,int u,int v,int extra,int u2=-1,int v2=-1){
        memset(state,0,sizeof state);calls=0;
        for(int x:startSlots)state[x]=2;
        if(u>=0)state[u]=3;
        if(v>=0)state[v]=3;
        if(u2>=0)state[u2]=3; if(v2>=0)state[v2]=3;
        for(int j=nal-extra;j<nal;j++)p.r[al[j]]={};
        p.n=0;
        for(int i=0;i<old.n;++i){
            int x=old.q[i];if(state[x])continue;
            if(!visit(x)&&isT[x])return forward(old,u,v,extra,u2,v2);
        }
        return trim();
    }
    static double energy(int n,Cost c,double f){
        double lambda=.07+3.9*f*f*f*f,mu=.002+.009*f;
        return n+lambda*max(0,c.peak-48)+mu*c.wall+(.008+.16*f*f)*c.over;
    }
    void record(Cost c){
        if(p.n<minRaw||(p.n==minRaw&&c.over<minOver)){
            minRaw=p.n;minOver=c.over; if(p.n<best)putDAG(prefix+"_"+P.id+"_"+to_string(p.n)+".dag");
            if(trace)cerr<<P.id<<" raw "<<p.n<<" peak "<<c.peak<<" excess "<<c.over<<" wall "<<c.wall<<" after "<<probes<<endl;
        }
        if(p.n>=best||c.peak>48)return;
        if(!emit(bestProg))throw runtime_error("unemittable improvement");
        best=p.n;save(prefix+"_"+P.id+".win");
        cerr<<"WIN "<<P.id<<" "<<P.prog.size()<<" -> "<<p.n<<" at "<<probes<<endl;
    }
    // Atomically insert 0-3 new values, evict u and optionally v, splice
    // all downstream uses, and prune the unused ancestors. pt is updated
    // only for accepted changes. Rejects restore the actual previous DAG.
    bool transaction(int u,int v,initializer_list<u64> w,double f,Cost &cur,bool pairMove,int effort=0){
        ++probes;
        int n0=nal;
        for(u64 x:w){
            if(!x||x>L||look(x)>=0||nal>=MV-2)break;
            enumerate(x);if(nTri+nrel>=MT-6)break;
            addLight(x);
        }
        int nadd=nal-n0;
        auto abortAdd=[&](){while(nal>n0)delLight(al[nal-1]);};
        if(nadd!=(int)w.size()){abortAdd();return false;}
        if(u>=0&&crit[u]&&nadd<=1&&v<0){
            // A sole dependency may itself become dead, so permit this
            // case occasionally; it cannot be pruned for all transactions.
            if(rng(8)){abortAdd();return false;}
        }
        Plan prev=p;
        if(!warm(prev,u,v,nadd)||p.n>best+3||(p.n==prev.n&&nadd==0&&u<0)){
            abortAdd();p=prev;return false;
        }
        bool stays[MV]={};
        for(int i=0;i<p.n;++i)stays[p.q[i]]=true;
        if(p.n>=prev.n&&nadd>0){
            bool used=false;for(int i=n0;i<nal;++i)used|=stays[al[i]];
            if(!used){abortAdd();p=prev;return false;}
        }
        ++proposed;if(pairMove)++paired;
        auto c=profile();
        bool raw=p.n<best;
        if(raw)++shorts;
        if(c.peak>48&&(raw||c.peak>50||effort||rng(6)==0)){
            int budget=effort?effort:(raw?600:100);
            if(c.peak<=54||raw){
                optimize(budget,.45,.04,48,.03);c=profile();
                if(raw&&c.peak>48&&(c.over<minOver||rng(40)==0))c=repair(3,max(budget,4000));
            }
        }
        bool improvement=raw&&c.peak<=48;
        record(c);
        double temp=.46*pow(.055/.46,f);
        double delta=energy(p.n,c,f)-energy(prev.n,cur,f);
        bool accept=improvement||(c.peak<=50&&(delta<=0||rng.u()<exp(-delta/temp)));
        if(!accept){abortAdd();p=prev;return false;}
        if(!check())throw runtime_error("invalid splice");
        ++accepted;if(pairMove)++pairedAcc;if(p.n<prev.n)++downhill;
        ++high[max(0,c.peak-48)];if(cur.peak>48&&c.peak<=48)++peakdrop;
        cur=c;
        int n1=nal;
        for(nal=n0;nal<n1;){++nal;pairs<true>(av[nal-1]);}
        for(int j=nal-1;j>=0;--j)if(!isS[al[j]]&&!stays[al[j]])delFull(al[j]);
        if(cost()!=p.n)throw runtime_error("set/plan size");
        if(pt.used>pt.mask*.56)rebuildPairs();
        update();return true;
    }
    int choose(int x,bool single){
        auto [a,b,o]=p.r[x];
        bool A=removable(a)&&a!=one,B=removable(b)&&b!=one;
        if(!A&&!B)return -1;
        if(!B)return a;if(!A)return b;
        if(single&&degree[a]!=degree[b])return degree[a]<degree[b]?a:b;
        return rng(2)?a:b;
    }
    template<class F> void invs(u64 x,u64 y,F f){
        // The inverse of +,-,*,/ includes both orientations; every quotient
        // is guarded by divisibility and every product by the puzzle limit.
        if(x!=y)f(x>y?x-y:y-x);
        if(y<=L-x)f(x+y);
        if(y>1&&x%y==0)f(x/y);
        if(x>1&&y%x==0)f(y/x);
        if(y>1&&x<=L/y)f(x*y);
    }
    bool singleMove(double f,Cost &c){
        int x=pivot[rng(nd)],u=choose(x,true);
        if(u<0)return false;
        if(degree[u]>1&&rng(4))return false;
        u64 hit=0;int ct=0;
        auto consider=[&](u64 w){
            if(w<=1||look(w)>=0||pt.cnt[pt.find(w)]<2)return;
            if(rng(++ct)==0)hit=w;
        };
        u64 X=val[x];int off=rng(nal);
        if(X%2==0)consider(X/2);
        u64 sq=sqrtl((long double)X);if(sq*sq==X)consider(sq);
        for(int i=0;i<nal;++i){
            int y=al[(i+off)%nal];if(y==x||y==u)continue;
            invs(X,val[y],consider);
            if(hit&&ct>1&&rng(2))break;
        }
        if(!hit)return false;
        return transaction(u,-1,{hit},f,c,false);
    }
    // Pivot through w2 = X op a and w1 = w2 op b. One table lookup
    // tests whether w1 can also be generated from the surviving bank.
    bool pairMove(double f,Cost &c){
        int x=pivot[rng(nd)],u=choose(x,true);
        if(u<0||degree[u]>2)return false;
        int v=choose(u,true);
        if(v<0||degree[v]>1){
            auto r=p.r[x];int z=r.a==u?r.b:r.a;
            if(z!=u&&removable(z)&&z!=one&&degree[z]==1)v=z;else v=-1;
        }
        if(v<0&&(rng.u()>.15*(1-f)||p.n>=best+2))return false;
        u64 w1=0,w2=0;int ct=0;bool fork=rng(4)==0;
        auto offer=[&](u64 a,u64 b){
            if(!a||!b||a==b||look(a)>=0||look(b)>=0||!pt.cnt[pt.find(a)])return;
            if(rng(++ct)==0){w1=a;w2=b;}
        };
        if(fork){
            for(int i=0;i<64&&!ct;++i){
                u64 a=av[rng(nal)],b=av[rng(nal)];
                invs(a,b,[&](u64 s){if(s>1&&look(s)<0)invs(val[x],s,[&](u64 t){offer(t,s);});});
            }
        }else{
            int bmax=nal, maxa=rng(8)?3:14;
            for(int i=0;i<maxa&&!ct;++i){
                int a=al[rng(nal)];if(a==x||a==u||a==v)continue;
                invs(val[x],val[a],[&](u64 b){
                    if(b<=1||look(b)>=0)return;
                    for(int j=0;j<bmax;++j){
                        int d=al[j];if(d==x||d==u||d==v)continue;
                        invs(b,av[j],[&](u64 q){if(q>1&&pt.cnt[pt.find(q)])offer(q,b);});
                    }
                });
            }
        }
        if(!ct)return false;
        return transaction(u,v,{w1,w2},f,c,true);
    }
    // Sample all pairs that close a triangle through the same new helper.
    // Probe both affected recipes together before scoring the move.
    bool triangle(double f,Cost &c){
        if(pt.cand.empty())return false;
        auto w=pt.cand[rng(pt.cand.size())];
        if(w<=1||look(w)>=0)return false;
        enumerate(w);
        if(nrel<2||rel[0].k>=4)return false;
        int opts[MV],n=0;
        auto add=[&](int x){
            if(x<0||fre(x))return;
            auto r=p.r[x];
            for(int a:{r.a,r.b})if(removable(a)&&a!=one&&n<MV&&degree[a]<=2&&find(opts,opts+n,a)==opts+n)opts[n++]=a;
        };
        for(int j=0;j<nrel;++j){add(rel[j].y);add(rel[j].z);}
        if(!n)return false;
        int u=opts[rng(n)],v=n>1?opts[rng(n)]:-1;
        if(v!=u&&v>=0&&transaction(u,v,{w},f,c,true))return true;
        if(transaction(u,-1,{w},f,c,false))return true;
        return v>=0&&v!=u&&transaction(v,-1,{w},f,c,false);
    }
    void anneal(double sec,int warmIts,int epochs){
        double t0=now();
        for(int cycle=0;cycle<epochs;++cycle){
            if(cycle&&!init(bestProg))throw runtime_error("restart");
            update();auto c=profile();
            if(!nd){record(c);break;}
            if(c.peak>48)c=repair(6,5000);
            record(c);
            if(cycle==0){
                for(int i=p.n-1;i>=0;i--){
                    int u=p.q[i];if(removable(u)&&!crit[u]&&transaction(u,-1,{},0,c,false))i=p.n;
                }
            }
            double start=now(),deadline=t0+sec*(cycle+1)/epochs;
            for(ll k=0;nd;++k){
                double t=now();if(t>=deadline)break;
                double f=(t-start)/(deadline-start);
                int type=rng(100);
                if(type<64)triangle(f,c);else if(type<85)singleMove(f,c);else pairMove(f,c);
                if((k&127)==0&&c.peak>48){
                    optimize(warmIts,.5,.015,48,.035);c=profile();record(c);
                }
                if((k&1023)==0){
                    for(int j=p.n-1;j>=0;--j){
                        int u=p.q[j];if(removable(u)&&!crit[u]&&transaction(u,-1,{},f,c,false))break;
                    }
                }
            }
            if(c.peak>48&&p.n<best){c=repair(8,warmIts*2);record(c);}
            if(c.peak>48){if(!init(bestProg))throw runtime_error("fallback");}
        }
        if(!init(bestProg))throw runtime_error("best");
        cerr<<P.id<<" "<<P.prog.size()<<" "<<best<<" raw "<<minRaw<<" over "<<minOver<<" probes "<<probes<<" eligible "<<proposed
            <<" acc "<<accepted<<" paired "<<paired<<"/"<<pairedAcc<<" level "<<high[0]<<"/"<<high[1]<<"/"<<high[2]<<" cool "<<peakdrop
            <<" short "<<shorts<<" cut "<<nFlow<<" dp "<<nDP<<" time "<<fixed<<setprecision(3)<<now()-t0<<endl;
    }
};
#ifndef REG_LIB
int main(int argc,char**argv){
    if(argc<4){cerr<<"reg_triwalk PREFIX SEED SECONDS [LIMIT] [EPOCHS] [EFFORT] [TRACE] < file.pfmt\n";return 1;}
    ios::sync_with_stdio(false);cin.tie(nullptr);cerr<<nounitbuf;
    CPU_CLOCK=true;
    int n=argc>4?stoi(argv[4]):1000;
    Puzzle puzzle;
    while(n-->0&&readPuzzle(cin,puzzle)){
        rng.s=hsh(stoull(argv[2]))^hash<string>{}(puzzle.id);if(!rng.s)rng.s=1;
        auto h=make_unique<RegWalk>(puzzle);h->prefix=argv[1];h->trace=argc>7;
        if(!h->init(puzzle.prog)||!h->check()||puzzle.regs!=48)throw runtime_error(puzzle.id+" invalid seed");
        h->anneal(stod(argv[3]),argc>6?stoi(argv[6]):1400,argc>5?stoi(argv[5]):1);
    }
}
#endif
