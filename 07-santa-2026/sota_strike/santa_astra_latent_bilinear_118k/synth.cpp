// New programs are constructed strictly from the puzzle and the chosen resource cover.
// The optional program file here encodes only the bases that we just synthesized.
#include "common.hpp"
struct Recipe {
    V a;
    int cost=999;
    void offer(const V& b){if((int)b.size()<cost){a=b;cost=b.size();}}
};
struct Split {u64 r,a,b,y;double estimate;};
struct Forge:Builder {
    const vector<Route>& rules;
    int mode;
    int anchored=0,viaMul=0,viaChain=0,viaDiv=0;
    Forge(const Puzzle& P,const vector<Route>& R,u64 seed,int md):Builder(P,seed),rules(R),mode(md){}
    void push(V& z,u64 x) const {
        if(x&&!has(x)&&find(z.begin(),z.end(),x)==z.end())z.push_back(x);
    }
    int price(u64 x)const{return !x||has(x)?0:one(x)?1:2;}
    bool quick(u64 t,V& ans)const{
        if(has(t))return true;
        if(one(t)){push(ans,t);return true;}
        for(auto v:tab.sortedV){
            u64 a=0;
            invOps(t,v,L,[&](u64 w){if(!a&&one(w))a=w;});
            if(a){push(ans,a);push(ans,t);return true;}
        }
        return false;
    }
    // Try all choices of an already-computed multiplier against the two
    // closest one-operation factors. Also consider products of two new
    // factors and short signed residuals. Costs are for distinct DAG nodes.
    Recipe plan(u64 x,int depth=0,int limit=14) {
        Recipe best;V small;
        if(quick(x,small)){best.offer(small);return best;}
        if(limit<3)return best;
        auto& A=tab.sortedV;auto& B=tab.s1vec;
        vector<Split> todo;todo.reserve(256);
        auto consider=[&](u64 a,u64 b,u64 y){
            if(!y||y>L)return;
            u64 r=x>=y?x-y:y-x;
            int base=(!has(y))+(a!=0&&!has(a))+(a!=b&&b!=0&&!has(b))+(r!=0);
            if(base>limit||base>=best.cost)return;
            if(!r||has(r)||one(r)||r==a||r==b){
                V z;push(z,a);push(z,b);push(z,y);push(z,r);push(z,x);
                best.offer(z);return;
            }
            if(r>=x||r==y||base+2>limit||base+2>=best.cost)return;
            double key=base+max(1.65,bits(r)*.158);
            if(key<best.cost+.7)todo.push_back({r,a,b,y,key});
        };
        auto neighbours=[&](u64 a,int span){
            if(a==0||x<a)return;
            auto at=(int)(lower_bound(B.begin(),B.end(),x/a)-B.begin());
            for(int j=max(0,at-span);j<min<int>(B.size(),at+span);j++){
                u64 b=B[j];
                if(b>L/a)break;
                if(a==1)consider(0,0,b);
                else consider(0,b,a*b);
            }
        };
        neighbours(1,16);
        for(auto a:A){
            if(a>1&&a<=x)neighbours(a,depth==0?3:1);
            if(a<x&&a>x/2)consider(0,0,a);
            if(a>x&&a<2*x)consider(0,0,a);
        }
        if(best.cost<=3)return best;
        // Exact balanced sum, difference and product of two one-op values.
        int pos=(int)B.size()-1;
        u64 root=(u64)sqrtl((long double)x)+1;
        for(u64 a:B){
            if(a>x)break;
            if(a<=root&&a>=2) {
                u64 q=x/a;
                while(pos>=0&&B[pos]>q)--pos;
                for(int j=max(0,pos);j<=pos+1&&j<(int)B.size();j++){
                    auto b=B[j];if(a>L/b)continue;
                    auto y=a*b;auto diff=x>=y?x-y:y-x;
                    if(diff>(x>>8)+65536)continue;
                    consider(a,b,y);
                }
            }
            if(x<100000000&&a<x&&one(x-a)){
                V z;push(z,a);push(z,x-a);push(z,x);best.offer(z);break;
            }
            if(x<100000000&&x+a<=L&&one(x+a)){
                V z;push(z,a);push(z,x+a);push(z,x);best.offer(z);break;
            }
        }
        if(best.cost<=3)return best;
        size_t count=min<size_t>(todo.size(),depth?14:72);
        auto comp=[](const Split& a,const Split& b){return a.estimate<b.estimate;};
        if(count<todo.size())nth_element(todo.begin(),todo.begin()+count,todo.end(),comp);
        todo.resize(count);sort(todo.begin(),todo.end(),comp);
        auto join=[&](const Split& s,V z){
            push(z,s.a);push(z,s.b);push(z,s.y);push(z,x);best.offer(z);
        };
        for(auto&s:todo){
            if(s.estimate>best.cost+1)break;
            V z;if(quick(s.r,z))join(s,z);
            if(best.cost<=4)break;
        }
        if(depth<2&&best.cost>4){
            int n=0;
            for(auto &s:todo){
                if(n>=(depth?1:3)||s.estimate>=best.cost+.2||s.r>=x/2)break;
                int rem=min(limit,best.cost-1)-(int)(s.a!=0)-(int)(s.b!=0)-(int)(!has(s.y))-1;
                if(rem<3)continue;
                n++;
                auto got=plan(s.r,depth+1,rem);
                if(got.cost<=rem)join(s,got.a);
            }
        }
        if(best.cost>limit)return {};
        return best;
    }
    // Build the short operands in a chosen route once, including exact
    // quotients and any shared signed correction.
    bool get(V& z,u64 w){
        if(!w||has(w)||find(z.begin(),z.end(),w)!=z.end())return true;
        if(quick(w,z))return true;
        V a;
        if(w<=65536&&ctor.buildSmall(w,tab,a)){
            for(auto x:a)push(z,x);
            return true;
        }
        auto u=plan(w,1,6);if(u.cost>6)return false;
        for(auto x:u.a)push(z,x);
        return true;
    }
    Recipe expand(const Route& r,u64 t){
        Recipe result;V z;
        if(r.kind=='R')return result;
        if(r.kind=='D'){
            if(get(z,r.a)&&get(z,r.b)){push(z,t);result.offer(z);}
            return result;
        }
        u64 y;
        if(r.kind=='C'){y=p.targets[r.parent];if(!has(y))return result;}
        else {
            if(!get(z,r.a)||!get(z,r.b))return result;
            y=r.a*r.b;push(z,y);
            if(r.c){if(!get(z,r.c))return result;y*=r.c;push(z,y);}
        }
        if(r.shift){
            if(!get(z,abs(r.shift)))return result;
            y=(i64)y+r.shift;push(z,y);
        }
        if(r.q>1){
            if(!get(z,r.q))return result;
            y*=r.q;push(z,y);
        }
        if(r.delta&&!get(z,abs(r.delta)))return result;
        assert((i64)y+r.delta==(i64)t);push(z,t);result.offer(z);
        return result;
    }
    // Reprice children after new intermediates become available. Evaluate
    // both adjacent balanced remainders for a perturbed multiple.
    void chain(u64 x,Recipe& best) {
        if(best.cost<=2)return;
        for(auto y:tab.sortedV)if(y>=256&&y<x){
            u64 q=(x+y/2)/y;
            if(!q||q>=(1U<<26))continue;
            auto z=(x+q/2)/q;
            if(abs((i64)y-(i64)z)>65536)continue;
            for(int d:{0,-1,1,2}){
                u64 b=d==2?y:z+d;
                if(q==1&&b!=y)continue;
                if(b>L/q||!b)continue;
                auto u=q*b;
                u64 r=abs((i64)x-(i64)u),s=abs((i64)b-(i64)y);
                if(r>65536)continue;
                int est=price(s)+(b!=y&&!has(b))+(q>1?price(q)+!has(u):0)+(r?price(r)+1:0);
                if(est>=best.cost||est>6)continue;
                V out;
                if((s&&!quick(s,out))||(q>1&&!quick(q,out))||(r&&!quick(r,out)))continue;
                push(out,b);push(out,u);push(out,x);best.offer(out);
            }
        }
    }
    void initial(){
        if(L<=32)return;
        int nbit=bit_width(p.targets.back());
        if(!has(1))put(1);
        for(auto x:{2,3,5,8,13,21})if(x<=L&&order.size()<11)put(x);
        int structured=count_if(rules.begin(),rules.end(),[](auto&r){return r.kind!='R';});
        bool dense=nbit>=35&&structured<=3;
        int level=dense?(nbit>53?22:(nbit>44?17:20)):max(8,min(21,nbit/2));
        int extra=max(0,(int)((dense?(mode?30:35):nbit>=31?16:9)-int(order.size())));
        for(int j=0;j<extra;j++){
            tab.syncVec();auto &s=tab.s1vec;
            if(s.empty())break;
            double target;
            if(j<extra/4)target=6.+rng.u()*max(3.,level*.68-6.);
            else if(j>=extra-3&&dense&&nbit>=45)target=nbit-level+rng.u()*2-2;
            else target=level-4.8+rng.u()*5.4;
            u64 w=0;double best=1e30;
            auto hit=lower_bound(s.begin(),s.end(),(u64)exp2(target));
            int a=hit-s.begin();
            for(int k=max(0,a-9);k<min<int>(s.size(),a+9);k++){
                u64 x=s[k];if(has(x))continue;
                double key=abs(bits(x)-target)+.14*rng.u();
                if(x>32&&x%2==0)key+=.09;
                if(key<best)w=x,best=key;
            }
            if(w)put(w);
        }
    }
    Program build(const Program& seed){
        if(L<=32){
            Program tiny;
            if(solveTinyExact(p,tiny)){
                // Allocate from the top of the register file for the new DAG.
                return Schedule(p,eval(p,tiny)).compile(rng);
            }
        }
        if(!seed.empty())add(eval(p,seed));
        initial();
        for(size_t j=0;j<p.targets.size();j++){
            auto t=p.targets[j];if(has(t))continue;
            tab.syncVec();auto &r=rules[j];
            auto h=expand(r,t);int prev=h.cost;
            if(h.cost>1){
                chain(t,h);
                if(h.cost>2){
                    auto g=plan(t,0,min(15,h.cost-1));
                    if(g.cost<h.cost)h=g;
                }
            }
            if(h.cost<999)add(h.a);
            if(!has(t))backward(t,12);
            else if(prev==h.cost&&prev<999){
                anchored++;
                if(r.kind=='M'||r.kind=='H')viaMul++;
                if(r.kind=='C')viaChain++;
                if(r.kind=='D')viaDiv++;
            }
        }
        return Schedule(p,order).compile(rng,8,.009);
    }
};
int main(int argc,char**argv){
    auto all=load();
    ifstream stream("decisions.txt"),jobs("pool_ready.txt");
    map<string,Program> seeds;string id;int n;while(jobs>>id>>n){
        auto &prog=seeds[id];prog.resize(n);
        for(auto &x:prog)jobs>>x.op>>x.a>>x.b>>x.d;
    }
    vector<vector<Route>> routes(all.size());
    for(size_t i=0;i<all.size();i++){
        auto &p=all[i];stream>>id>>n;assert(stream&&id==p.id);
        V vals(n);for(auto& x:vals)stream>>x;
        if(n){Puzzle a=p;a.targets=vals;assert(validateProg(a,seeds.at(id))>=0);}
        routes[i].resize(p.targets.size());
        for(auto&r:routes[i])stream>>r.kind>>r.a>>r.b>>r.c>>r.parent>>r.shift>>r.delta>>r.q;
        assert(stream);
    }
    int threads=argc>1?atoi(argv[1]):3,count=argc>2?atoi(argv[2]):1000;
    int tries=argc>3?atoi(argv[3]):1;
    string tag=argc>4?argv[4]:"fresh";
    assert(threads>0&&threads<=3&&count>0&&count<=1000);
    atomic<int> work{0};mutex lock;double start=nowSec();int done=0,total=0;
    ofstream stats(tag+"_build.csv"),file(tag+".csv");file<<"id,program\n";
    stats<<"id,ops,from_cover,products,chains,divisions,mode,seconds\n";
    auto process=[&](){
        while(true){
            int i=work++;if(i>=count)return;double t0=nowSec();auto&p=all[i];
            Program best;int used=0,mul=0,chain=0,divs=0,mode=0;
            for(int pass=0;pass<tries;pass++){
                Forge f(p,routes[i],p.L^((pass+1)*198321ULL),pass);
                auto pr=f.build(as_const(seeds).count(p.id)?as_const(seeds).at(p.id):Program{});
                if(!pr.empty()&&validateProg(p,pr)>=0&&(best.empty()||pr.size()<best.size())){
                    best=move(pr);used=f.anchored;mul=f.viaMul;chain=f.viaChain;divs=f.viaDiv;mode=pass;
                }
            }
            if(best.empty()){
                Builder b(p,15282);for(auto t:p.targets)b.binary(t);
                best=Schedule(p,b.order).compile(b.rng);
            }
            if(best.empty()||validateProg(p,best)<0)throw runtime_error(p.id);
            lock_guard<mutex> l(lock);
            total+=best.size();program(file,p.id,best);
            stats<<p.id<<','<<best.size()<<','<<used<<','<<mul<<','<<chain<<','<<divs<<','<<mode<<','<<nowSec()-t0<<'\n';
            if(++done%20==0){stats.flush();file.flush();cerr<<done<<" puzzles, "<<total<<" ops in "<<nowSec()-start<<"s\n";}
        }
    };
    vector<thread>workers;
    for(int i=1;i<threads;i++)workers.emplace_back(process);
    process();for(auto&th:workers)th.join();
}
