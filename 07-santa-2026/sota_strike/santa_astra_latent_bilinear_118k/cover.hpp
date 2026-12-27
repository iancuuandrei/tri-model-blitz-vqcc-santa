// Costed cover of the target hypergraph. Use exact arithmetic for all witnesses.
// Each root choice charges the resources it actually needs. Parent arcs always
// point from an earlier target, so minimizing incoming edges at fixed prices
// solves the directed branching with a virtual source, without cycle repair.
struct Edge { uint32_t a,b,c; int16_t d; uint16_t target; };
static_assert(sizeof(Edge)==16);
struct Route {
    // M: a*b[*c] + delta.  C: (target[parent]+shift)*q + delta.
    // H: (a*b+shift)*q + delta.  D: a/b.  R: direct synthesis.
    char kind='R';
    u64 a=0,b=0,c=0; int parent=-1;
    i64 shift=0,delta=0;
    u64 q=1;
    array<u64,7> resources{};
    int count=0;
    double fixed=0,guess=0;
    void need(u64 x) {
        if(!x)return;
        for(int i=0;i<count;i++)if(resources[i]==x)return;
        resources.at(count++)=x;
    }
};
static double bits(u64 v){return log2((double)max<u64>(1,v));}
struct Cover {
    const Puzzle &p;
    const vector<u64>& T;
    int m;
    unordered_map<u64,u32> uses,mult;
    unordered_map<u64,int> prices;
    unordered_map<u64,u32> anchor;
    unordered_set<u64> cheap;
    vector<vector<Route>> candidates;
    vector<Route> routes;
    vector<u64> pool;
    int pairCount=0,tripleCount=0,chainCount=0,hubCount=0,divCount=0;
    double objective=0;
    explicit Cover(const Puzzle& P):p(P),T(p.targets),m((int)T.size()),candidates(m),routes(m) {
        for(auto v:p.start)prices[v]=0;
        auto put=[&](u64 x,int c){auto [it,b]=prices.emplace(x,c); if(!b)it->second=min(c,it->second);};
        put(1,1);
        vector<u64> first{1};
        for(auto v:p.start)for(auto w:p.start)fwdOps(v,w,p.L,[&](u64 x){put(x,1);first.push_back(x);});
        for(auto v:first) {
            for(auto w:p.start)fwdOps(v,w,p.L,[&](u64 x){put(x,2);});
            fwdOps(v,v,p.L,[&](u64 x){put(x,2);});
        }
        for(auto [v,k]:prices)if(k<2)cheap.insert(v);
    }
    double weight(u64 x) const {
        if(!x)return 0;
        auto it=prices.find(x);
        if(it!=prices.end())return min((double)it->second,.81+bits(x)*.19);
        return max(1.05,.72+bits(x)*.185);
    }
    double single(u64 x) const {
        return max(1.,.80+bits(x)*.156);
    }
    void structure() {
        // Squares and complete product triangles detect helpers even when the
        // actual offsets were not in the two-operation dictionary.
        unordered_map<u64,int> votes;
        for(auto t:T)if(t>=100000) {
            auto a=(u64)llround(sqrtl(t));
            if(a>=500 && abs((i64)(a*a)-(i64)t)<=min<u64>(65536,max<u64>(100,a/12)))votes[a]+=3;
        }
        for(int j=0;j<m;j++) for(int i=0;i<j;i++)for(int k=0;k<m;k++){
            if(i==k||j==k||T[i]<100000)continue;
            long double z=(long double)T[i]*T[j]/T[k];
            if(z<1000000||z>4.6e15)continue;
            u64 a=(u64)llround(sqrtl(z)),b=(T[i]+a/2)/a,c=(T[j]+a/2)/a;
            if(min(b,c)<1000 ||max(b,c)>=(1U<<26))continue;
            i64 eps=min<u64>(65536,min({a,b,c})/6);
            if(abs((i64)T[i]-(i64)(a*b))<=eps&&abs((i64)T[j]-(i64)(a*c))<=eps&&abs((i64)T[k]-(i64)(b*c))<=eps)
                votes[a]++,votes[b]++,votes[c]++;
        }
        vector<pair<int,u64>> rank;
        for(auto [a,n]:votes)if(n>=1&&a<(1<<26))rank.push_back({n,a});
        sort(rank.rbegin(),rank.rend());if(rank.size()>48)rank.resize(48);
        for(auto [n,a]:rank) for(int j=0;j<m;j++){
            u64 t=T[j],b=(t+a/2)/a;
            if(b<1000||b>=(1U<<26)||a*b>p.L)continue;
            auto err=abs((i64)t-(i64)(a*b));
            if(err>min<u64>(65536,min(a,b)/5))continue;
            if(a!=b&&n<2&&!votes.count(b))continue;
            anchor[a]|=1U<<j;anchor[b]|=1U<<j;
        }
        // Count possible multipliers on distinct child targets, not the
        // number of aliases generated from one parent.
        for(int j=0;j<m;j++)for(int i=0;i<j;i++)if(T[i]>128){
            auto q=(T[j]+T[i]/2)/T[i]; if(q<2||q>=(1<<26))continue;
            auto b=(T[j]+q/2)/q;
            if(abs((i64)b-(i64)T[i])<=65536 && abs((i64)(b*q)-(i64)T[j])<=4096)mult[q]|=1U<<j;
        }
    }
    void add(int j,Route r){
        u64 t=T[j],prod=0;
        if(r.kind=='R'){r.fixed=single(t);candidates[j].push_back(r);return;}
        if(r.kind=='M'||r.kind=='H'){
            r.need(r.a);r.need(r.b);r.need(r.c);
            prod=r.a*r.b;
            if(r.c){r.fixed++;prod*=r.c;}
            r.fixed++;
        }else if(r.kind=='C'){prod=T[r.parent];}
        else if(r.kind=='D'){
            if(!r.b||r.a%r.b||r.a/r.b!=t||r.a>p.L)return;
            r.need(r.a);r.need(r.b);r.fixed=1;
            candidates[j].push_back(r);return;
        }
        if(!prod||prod>p.L||(i64)prod+r.shift<=0)return;
        if(r.shift){r.need(abs(r.shift));r.fixed++;prod=(i64)prod+r.shift;}
        if(prod>p.L/r.q)return;
        if(r.q>1){r.need(r.q);r.fixed++;prod*=r.q;}
        r.delta=(i64)t-(i64)prod;
        if(r.delta){r.need(abs(r.delta));r.fixed++;}
        for(int x=0;x<r.count;x++)if(r.resources[x]==t)return;
        candidates[j].push_back(r);
    }
    void pert(int j,u64 v,int parent,u64 a=0,u64 b=0) {
        auto t=T[j];
        if(v<128||v>t+65536)return;
        u64 q=(t+v/2)/v;if(!q||q>=(1<<26))return;
        i64 s=(i64)((t+q/2)/q)-(i64)v;
        if(abs(s)>65536)return;
        for(int d:{0,1,-1,2,-2,3}){
            i64 sh=d==3?0:s+d;
            if(d==3&&abs(s)<=2)continue;
            if(q==1&&sh)continue;
            if((i64)v+sh<=0||((i64)v+sh)>(i64)(p.L/q))continue;
            auto err=abs((i64)t-((i64)v+sh)*(i64)q);
            if(err>65536||(d&&sh&&err>4096))continue;
            Route r;r.kind=parent<0?'H':'C';r.parent=parent;r.a=a;r.b=b;r.q=q;r.shift=sh;
            add(j,r);
        }
    }
    void build(const vector<Edge>& edges){
        structure();
        uses.reserve(edges.size()/2+64);
        for(auto e:edges)if(!e.c)uses[e.a]|=1U<<e.target,uses[e.b]|=1U<<e.target;
        for(auto [a,mask]:anchor)uses[a]|=mask;
        for(int j=0;j<m;j++)add(j,{});
        // All edges contribute to incidence, then bound the search by retaining
        // only plausible activations. Triple subproducts can be shared too.
        unordered_map<u64,u32> three;
        for(auto e:edges)if(e.c) {
            u32 mask=1U<<e.target;
            three[e.a]|=mask;three[e.b]|=mask;three[e.c]|=mask;
        }
        auto repeats=[&](u64 x,u32 mask,auto& map){
            auto it=map.find(x);return it!=map.end()&&(it->second&~mask);
        };
        for(auto e:edges){
            u32 mask=1U<<e.target;
            if(e.c){
                if(!repeats(e.a,mask,three)&&!cheap.count(e.a))continue;
                if(!repeats(e.b,mask,three)&&!cheap.count(e.b))continue;
                if(!repeats(e.c,mask,three)&&!cheap.count(e.c)&&e.d)continue;
                if(e.d&&abs(e.d)>8&&!cheap.count(abs(e.d)))continue;
            }else if(e.a!=e.b && !repeats(e.a,mask,uses)&&!repeats(e.b,mask,uses)&&e.d&&!cheap.count(e.a)&&!cheap.count(e.b))continue;
            Route r;r.kind='M';r.a=e.a;r.b=e.b;r.c=e.c;add(e.target,r);
        }
        vector<pair<int,u64>> order;
        for(auto [x,mask]:anchor)order.push_back({__builtin_popcount(mask),x});
        sort(order.rbegin(),order.rend());if(order.size()>16)order.resize(16);
        for(auto [n,a]:order) for(auto [k,b]:order) if(a<=b&&a<=p.L/b){
            auto prod=a*b;
            for(int j=0;j<m;j++){
                if(abs((i64)T[j]-(i64)prod)<=65536){
                    Route r;r.kind='M';r.a=a;r.b=b;add(j,r);
                } else if(n+k>=3&&prod<T[j])pert(j,prod,-1,a,b);
            }
        }
        for(int j=0;j<m;j++)for(int i=0;i<j;i++){
            pert(j,T[i],i);
            // Shared exact products may be synthesized once and divided in
            // either direction. They are roots, never reverse parent arcs.
            auto g=gcd(T[i],T[j]);auto d=T[i]/g;
            if(d<=p.L/T[j]&&T[j]/g<=65536){
                u64 h=d*T[j];
                for(int l:{i,j})if(h>T[l]){
                    Route r;r.kind='D';r.a=h;r.b=h/T[l];add(l,r);
                }
            }
        }
        // Bound each family independently. Resource prices here are only for
        // shortlisting. Coordinate descent below pays once for actual use.
        for(int j=0;j<m;j++) {
            auto &cs=candidates[j];
            for(auto &r:cs){
                r.guess=r.fixed;
                for(int l=0;l<r.count;l++){
                    auto x=r.resources[l];
                    auto val=[&](auto &d){auto i=d.find(x);return i==d.end()?0:popcount(i->second);};
                    int n=max({1,val(uses),val(mult),2*val(anchor)});
                    if(r.c&&x>=2048)n=max(n,min(3,val(three)));
                    r.guess+=weight(x)/(1+.58*sqrt((double)n-1));
                }
            }
            sort(cs.begin(),cs.end(),[](auto&a,auto&b){return a.guess<b.guess;});
            int cnt[256]={};int ptr=0;
            set<tuple<char,u64,u64,u64,int,i64>> uniq;
            for(auto &r:cs){
                int h=r.c?'T':r.kind; if(cnt[h]>=16)continue;
                if(!uniq.emplace(r.kind,r.a,r.b,r.c,r.parent,r.shift).second)continue;
                cnt[h]++;cs[ptr++]=r;
            }
            cs.resize(ptr);
        }
    }
    void solve(Rng& rng,int trials=16) {
        // Fixed-charge hypergraph objective. Alternate assignment and
        // repricing. A root and its parent arcs form a branching, not a cycle.
        objective=1e90;
        vector<int> order(m);iota(order.begin(),order.end(),0);
        for(int trial=0;trial<trials;trial++){
            vector<int> sel(m,-1);
            unordered_map<u64,int> paid;
            auto adjust=[&](int j,int h){
                if(sel[j]<0)return;
                auto&r=candidates[j][sel[j]];
                for(int l=0;l<r.count;l++)paid[r.resources[l]]+=h;
            };
            for(int pass=0;pass<6;pass++){
                for(int x=m-1;x>0;x--)swap(order[x],order[rng(x+1)]);
                for(int j:order){
                    adjust(j,-1);double best=1e90;int bi=-1;
                    for(int i=0;i<(int)candidates[j].size();i++){
                        auto &r=candidates[j][i];double cost=r.fixed;
                        for(int l=0;l<r.count;l++){
                            auto x=r.resources[l];
                            if(!paid[x])cost+=weight(x);
                        }
                        double a=pass==0?.90:pass==1?.44:pass==2?.16:0;
                        if(trial&&pass<3)a=min(1.,a+.12*rng.u());
                        double score=cost*(1-a)+r.guess*a+((trial&&pass<3)?.85*rng.u():0);
                        if(score<best){bi=i;best=score;}
                    }
                    sel[j]=bi;adjust(j,1);
                }
            }
            double cost=0;
            for(int j=0;j<m;j++)cost+=candidates[j][sel[j]].fixed;
            for(auto [x,n]:paid)if(n)cost+=weight(x);
            if(cost<objective){objective=cost;for(int j=0;j<m;j++)routes[j]=candidates[j][sel[j]];}
        }
        map<u64,int> freq;
        set<u64> f;
        for(auto &r:routes){
            if(r.kind=='M'){if(r.c)tripleCount++;else pairCount++;}
            if(r.kind=='C')chainCount++;
            if(r.kind=='H')hubCount++;
            if(r.kind=='D')divCount++;
            if(r.kind=='M'||r.kind=='H'){
                f.insert(r.a);f.insert(r.b);if(r.c)f.insert(r.c);
            }
            for(int i=0;i<r.count;i++)freq[r.resources[i]]++;
        }
        for(auto [x,n]:freq)if(!binary_search(T.begin(),T.end(),x)&&(!prices.count(x)||prices[x]>0)
               && (f.count(x)||n>1))pool.push_back(x);
        sort(pool.begin(),pool.end(),[&](u64 a,u64 b){return std::tuple(!f.count(a),-freq[a],a)<std::tuple(!f.count(b),-freq[b],b);});
        if(pool.size()>18)pool.resize(18);
    }
};
