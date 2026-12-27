// Joint cut replacement. Enumerate arithmetic equalities over the incumbent
// and the independently synthesized donor DAG. A helper can serve several
// cuts simultaneously. Check reference counts before scheduling whole DAGs.
#include "common.hpp"
struct Eq {
    int a,b,z;
    char op;
};
struct Entry {
    u64 value;int head=-1;
};
struct Link {int a,b,prev;char op;};
struct Joint {
    const Puzzle &p;
    Rng& rng;
    V v;
    int k,n;
    vector<int> targets,refs;
    vector<Eq> defs;
    FastHash index;
    vector<Link> links;
    vector<Entry> mid;
    vector<pair<int,Program>> improved;
    Program incumbent;
    unordered_set<u64> donors;
    int possible=0,passed=0;
    Joint(const Puzzle& P,const Program& prog,const Program& donor,Rng& r):p(P),rng(r),v(P.start),incumbent(prog) {
        k=v.size();n=k;
        index.init(18);
        for(int i=0;i<k;i++){index.setIfAbsent(v[i],i+1);defs.push_back({i,i,i,' '});}
        vector<int> rg(48);iota(rg.begin(),rg.end(),0);
        for(auto [op,a,b,d]:prog){
            int x=rg[a],y=rg[b];auto i=v[x],j=v[y];
            u64 z=op=='+'?i+j:op=='-'?i-j:op=='*'?i*j:i/j;
            if(auto h=index.get(z)){rg[d]=h-1;continue;}
            rg[d]=n;index.setIfAbsent(z,n+1);
            defs.push_back({x,y,n++,op});v.push_back(z);
        }
        for(auto x:eval(p,donor))if(!index.has(x))donors.insert(x);
        refs.resize(n+5);
        for(int i=k;i<n;i++){auto d=defs[i];refs[d.a]++;refs[d.b]++;}
        for(auto x:p.targets){auto i=(int)index.get(x)-1;targets.push_back(i);refs[i]++;}
        v.resize(n+5);defs.resize(n+5);
        // Only nontrivial identities are useful.
        links.reserve(n*n*2);mid.reserve(n*n*2);
        for(int a=0;a<n;a++)for(int b=0;b<=a;b++){
            u64 x=v[a],y=v[b];int i=a,j=b;
            if(x<y){swap(x,y);swap(i,j);}
            if(x+y<=p.L) record(x+y,i,j,'+');
            if(x>y)record(x-y,i,j,'-');
            if(y>1&&x<=p.L/y)record(x*y,i,j,'*');
            if(y>1&&x%y==0&&x>y)record(x/y,i,j,'/');
        }
    }
    void record(u64 z,int a,int b,char op){
        int id=index.get(z)-1;
        if(id<0){
            id=n+mid.size();index.setIfAbsent(z,id+1);mid.push_back({z,-1});
        }
        if(id>=n){
            auto &m=mid[id-n];
            links.push_back({a,b,m.head,op});m.head=links.size()-1;
        }
    }
    // A definition h = a op b can feed a or b in the reverse direction.
    void invert(const Link& e,int h,vector<Eq>& alt) const{
        auto [a,b,pr,op]=e;
        if(a==b)return;
        if(a>=k){
            if(op=='+')alt.push_back({h,b,a,'-'});
            if(op=='-')alt.push_back({h,b,a,'+'});
            if(op=='*')alt.push_back({h,b,a,'/'});
            if(op=='/')alt.push_back({h,b,a,'*'});
        }
        if(b>=k){
            if(op=='+')alt.push_back({h,a,b,'-'});
            if(op=='-')alt.push_back({a,h,b,'-'});
            if(op=='*')alt.push_back({h,a,b,'/'});
            if(op=='/')alt.push_back({a,h,b,'/'});
        }
    }
    vector<int> cnt,marks,ready;
    V order;
    int cheapest=INT_MAX;
    vector<V> winners;
    bool visit(int x){
        if(x<k||marks[x]==2)return true;
        if(marks[x])return false;
        marks[x]=1;
        if(!visit(defs[x].a)||!visit(defs[x].b))return false;
        marks[x]=2;order.push_back(v[x]);return true;
    }
    void assess(const Eq* change,int m,int ext){
        // Need to eliminate at least ext+1 old values to improve.
        Eq old[6];cnt=refs;ready.clear();
        for(int l=0;l<m;l++){
            auto d=change[l];
            if(d.z<k||d.a==d.z||d.b==d.z)return;
            for(int j=0;j<l;j++)if(d.z==change[j].z)return;
            old[l]=defs[d.z];
            if(d.z<n)cnt[old[l].a]--,cnt[old[l].b]--;
            cnt[d.a]++;cnt[d.b]++;
        }
        for(int l=0;l<m;l++)if(old[l].z<n&&change[l].z<n){
            if(!cnt[old[l].a]&&old[l].a>=k)ready.push_back(old[l].a),cnt[old[l].a]=-1;
            if(!cnt[old[l].b]&&old[l].b>=k)ready.push_back(old[l].b),cnt[old[l].b]=-1;
        }
        if(ready.empty())return;
        for(int l=0;l<m;l++)defs[change[l].z]=change[l];
        for(int l=0;l<(int)ready.size();l++){
            auto d=defs[ready[l]];
            for(int x:{d.a,d.b})if(x>=k&&--cnt[x]==0)ready.push_back(x);
        }
        if((int)ready.size()>ext){
            possible++;order.clear();marks.assign(n+ext,0);bool valid=true;
            for(int j=k;j<n;j++)if(cnt[j]>0&&!visit(j)){valid=false;break;}
            if(valid){
                int cost=order.size();passed++;
                if(cost<cheapest){cheapest=cost;winners.clear();}
                if(cost==cheapest&&winners.size()<24&&find(winners.begin(),winners.end(),order)==winners.end())winners.push_back(order);
            }
        }
        for(int l=0;l<m;l++)defs[change[l].z]=old[l];
    }
    void tryHelper(const Entry& h){
        vector<Eq> alt;
        for(int j=h.head;j!=-1;j=links[j].prev)invert(links[j],n,alt);
        if(alt.empty())return;
        v[n]=h.value;
        int ntry=0;
        for(int j=h.head;j!=-1&&ntry<12;j=links[j].prev,ntry++){
            auto lnk=links[j];Eq ops[5]={{lnk.a,lnk.b,n,lnk.op}};
            int tries=0;
            for(auto a:alt){
                if(a.z==lnk.a||a.z==lnk.b)continue;
                ops[1]=a;
                auto o=defs[a.z];
                if((o.a>=k&&refs[o.a]<=2)||(o.b>=k&&refs[o.b]<=2))assess(ops,2,1);
                for(auto b:alt){
                    if(b.z>=a.z||b.z==lnk.a||b.z==lnk.b)continue;
                    ops[2]=b;
                    auto u=defs[b.z];
                    if(min({refs[o.a],refs[o.b],refs[u.a],refs[u.b]})>3)continue;
                    assess(ops,3,1);
                    if(alt.size()<=9)for(auto c:alt)if(c.z<b.z&&c.z!=lnk.a&&c.z!=lnk.b){
                        ops[3]=c;assess(ops,4,1);
                    }
                    if(++tries>100)break;
                }
                if(tries>100)break;
            }
        }
    }
    void donorTwo(const Entry& h){
        // Try a donor helper even if it is missing exactly one operand.
        for(int b=0;b<n;b++){
            u64 x=h.value,y=v[b];
            auto bridge=[&](u64 z,char op,bool rev){
                int u=index.get(z)-1;
                if(u<n||u>=n+(int)mid.size())return;
                const auto& g=mid[u-n];
                auto t=links[g.head];
                Eq alt[6]={{t.a,t.b,n,t.op},{rev?b:n,rev?n:b,n+1,op}};
                v[n]=z;v[n+1]=x;
                vector<Eq> sub;
                for(int l=h.head;l!=-1;l=links[l].prev)invert(links[l],n+1,sub);
                for(auto a:sub){
                    if(a.z==b)continue;
                    alt[2]=a;assess(alt,3,2);
                    for(auto c:sub)if(c.z<a.z&&c.z!=b){
                        alt[3]=c;assess(alt,4,2);
                    }
                }
            };
            if(x>y)bridge(x-y,'+',false);
            if(y>x)bridge(y-x,'-',true);
            if(x+y<=p.L)bridge(x+y,'-',false);
            if(y>1&&x%y==0)bridge(x/y,'*',false);
            if(x>1&&x<=p.L/y)bridge(x*y,'/',false);
        }
    }
    Program run(){
        for(auto&h:mid)if(links[h.head].prev>=0)tryHelper(h);
        for(auto u:donors){
            int j=index.get(u)-1;
            if(j>=n)donorTwo(mid[j-n]);
        }
        int tries=0;
        for(auto& w:winners){
            auto proposal=Schedule(p,w).compile(rng,5,.008);
            if(!proposal.empty()&&validateProg(p,proposal)>=0&&proposal.size()<incumbent.size())incumbent=move(proposal);
            if(++tries>=6||(int)incumbent.size()==cheapest)break;
        }
        return incumbent;
    }
};
map<string,Program> readProg(const string& filename){
    ifstream f(filename);map<string,Program> data;string id;int n;
    while(f>>id>>n){auto&v=data[id];v.resize(n);for(auto& x:v)f>>x.op>>x.a>>x.b>>x.d;}
    return data;
}
int main(int argc,char**argv){
    if(argc!=5)return 1;
    auto all=load();auto lhs=readProg(argv[1]);auto rhs=readProg(argv[2]);
    int run=0,total=0,saved=0,improved=0;double start=nowSec();
    ofstream out(argv[3]);out<<"id,program\n";
    for(auto &p:all){
        auto prog=lhs.at(p.id);int orig=prog.size();Rng rng(p.L^8881819);
        if(validateProg(p,prog)<0||validateProg(p,rhs.at(p.id))<0)return 5;
        for(int it=0;it<2;it++){
            auto job=make_unique<Joint>(p,prog,rhs.at(p.id),rng);
            auto candidate=job->run();
            if(candidate.size()>=prog.size())break;
            prog=move(candidate);
        }
        if(validateProg(p,prog)<0)return 6;
        if((int)prog.size()<orig){saved+=orig-prog.size();improved++;}
        total+=prog.size();program(out,p.id,prog);
        if(++run%50==0)cerr<<run<<" puzzles, "<<improved<<" improved, "<<saved<<" saved in "<<nowSec()-start<<"s\n";
        if(run>=atoi(argv[4]))break;
    }
    cerr<<"total="<<total<<'\n';
}
