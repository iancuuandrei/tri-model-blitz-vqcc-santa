// SPDX-License-Identifier: Apache-2.0
// Complete the cases of stable sets with two or four fixed orbits.
// Same primary search without a second entry point.
#define PAIR36_UTILITIES
#include "paired36.cpp"
namespace {
int raw[64],c64[4096],inv[64],mt[64][4096];
constexpr U unit=UINT64_C(0xfffffffffffffff)/63;
U project(U x){return x^((x&63)*unit);}
int low(U x){assert(x);return 6*(__builtin_ctzll(x)/6);}
U scale(U x,int k){
    U y=0;
    for(int i=0;i<60;i+=12)y|=U(mt[k][(x>>i)&4095])<<i;
    return y;
}
U unitize(U x){if(!x)return 0;return scale(x,inv[(x>>low(x))&63]);}
void field(){
    initialize();
    for(int i=0;i<64;i++){
        for(int k=0;k<6;k++)if((i>>k)&1)raw[i]^=p[k*65];
        c64[raw[i]]=i;
    }
    for(int i=0;i<64;i++){
        inv[i]=i?c64[p[red(-lg[raw[i]])]]:0;
        for(int k=0;k<4096;k++)mt[i][k]=c64[mul(raw[i],raw[k&63])]|(c64[mul(raw[i],raw[k>>6])]<<6);
        if(i)assert(mt[i][inv[i]]==1);
    }
    assert(unit*63==((U(1)<<60)-1));
}
struct Point{U v;Pair id;};
void more(int r,bool fast){
    auto f=spec(r,1),h=spec(r,2);Pair one{0,0};
    std::vector<Point> pts;
    for(int i=0;i<63;i++)for(int j=0;j<63;j++)if(i||j){
        Pair a{65*i,65*j};U x=unitize(project(masks(a,f)[6]));
        if(x)pts.push_back({x,a});else assert(!good(f,{one,a,one,one},2));
    }
    std::sort(pts.begin(),pts.end(),[](Point a,Point b){return a.v<b.v;});
    std::vector<Point> u;
    for(auto g:pts){
        if(!u.empty()&&u.back().v==g.v){assert(!good(f,{one,u.back().id,g.id,one},3));continue;}
        u.push_back(g);
    }
    // Project from each first point. Every collinear triple has a unique
    // smallest member. Only full 60-bit keys can match.
    std::vector<int> start(16384,-1),nxt(u.size());std::vector<U> proj(u.size());
    U triples=0,h4=0,p4=0;
    for(size_t i=0;i<(fast?std::min(size_t(30),u.size()):u.size());i++){
        std::fill(start.begin(),start.end(),-1);
        int k=low(u[i].v);
        U sc[64];for(int c=0;c<64;c++)sc[c]=scale(u[i].v,c);
        for(size_t j=i+1;j<u.size();j++){
            auto x=u[j].v;
            auto y=unitize(x^sc[(x>>k)&63]);assert(y);
            int hash=hash64(y)&16383;
            for(int t=start[hash];t!=-1;t=nxt[t])if(y==proj[t]){
                triples++;
                Atoms m{one,u[i].id,u[j].id,u[t].id};
                if(good(f,m)){h4++;if(good(h,m)&&p4++==0)hit(r,41,m);}
            }
            proj[j]=y;nxt[j]=start[hash];start[hash]=int(j);
        }
    }
    // Mixed pair and two fixed atoms. Use all normalized single points,
    // with all 63 nonzero multiples in the index.
    bank.clear();std::fill(head.begin(),head.end(),-1);
    for(size_t i=0;i<u.size();i++)for(int k=1;k<64;k++){
        U z=scale(u[i].v,k);auto&v=head[hash64(z)];
        bank.push_back({z,int(i),v});v=int(bank.size())-1;
    }
    U probes=0,inter=0,h2=0,p2=0;
    for(int a=0;a<(fast?3:315);a++)for(int b=0;b<4095;b++){
        Pair v{a,b};auto w=masks(v,f);U g=w[0];
        for(int q=0;q<65;q++){
            if(q==64)g=w[6];else if(q)g^=w[6+__builtin_ctz(q)];
            U x=project(g);if(!x)continue;
            probes++;
            for(int j=head[hash64(x)];j!=-1;j=bank[j].next)if(bank[j].key==x){
                inter++;
                Atoms m{one,u[bank[j].owner].id,v,frob(v,64)};
                if(good(f,m)){h2++;if(good(h,m)&&p2++==0)hit(r,21,m);}
            }
        }
    }
    std::cout<<"FIXED "<<r<<" "<<u.size()<<" "<<triples<<" "<<h4<<" "<<p4<<" "<<probes<<" "<<inter<<" "<<h2<<" "<<p2<<"\n"<<std::flush;
}
}
int main(int argc,char**){
    field();
    for(int r=1;r<=(argc>1?1:10);r++)more(r,argc>1);
}
