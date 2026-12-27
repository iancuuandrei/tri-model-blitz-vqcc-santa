// Necessary support screen over GF(4). Quotient out the exact span N
// of all short-orbit squares, leaving the 12 multiplication slices last.
#include <cstdint>
#include <bit>
#include <iostream>
#include <array>
#include <vector>
#include <map>
#include <algorithm>
#include <stdexcept>
#include <tuple>
using namespace std;
using U=__uint128_t;
using u32=uint32_t;
using u64=uint64_t;
constexpr U mask=~U(0)/3;
inline U times(U x,int c){
    U a=x&mask,b=x^a;
    U z=(a<<1)^b^(b>>1);
    return ((c&1)?x:0)^((c&2)?z:0);
}
inline int low(U x){return (u64(x)?countr_zero(u64(x)):64+countr_zero(u64(x>>64)))/2;}
inline int coord(U x,int j){return int(x>>(j*2))&3;}
inline int inv(int c){return c==1?1:5-c;}
inline u32 norm(u32 x){return times(x,inv(coord(x,low(x))));}
U read_word(){
    string s;if(!(cin>>s))throw runtime_error("invalid input");
    U z=0;
    for(char c:s){
        if(c<'0'||c>'9')throw runtime_error("invalid integer");
        z=z*10+(c-'0');
    }
    return z;
}
u32 T[2][4096]{};
U Q[78],single[4][64],crosses[4][4][4096];
int quotient=0;
U truncation=0;
inline u32 next_form(u32 p){return T[0][p&4095]^T[1][p>>12];}
U direct(u32 v){
    U a=0;
    for(int i=0,k=0;i<12;i++)
        for(int j=i;j<12;j++,k++)
            a^=times(Q[k],times(coord(v,i),coord(v,j)));
    return a;
}
inline U square(u32 p){
    int a=p&63,b=(p>>6)&63,c=(p>>12)&63,d=p>>18;
    return single[0][a]^single[1][b]^single[2][c]^single[3][d]
        ^crosses[0][1][a+64*b]^crosses[0][2][a+64*c]^crosses[0][3][a+64*d]
        ^crosses[1][2][b+64*c]^crosses[1][3][b+64*d]^crosses[2][3][c+64*d];
}
struct Span{
    U row[64]{};
    int rank=0,qr=0;
    void add(U z){
        while(z){
            int k=low(z),a=coord(z,k);
            if(!row[k]){
                row[k]=times(z,inv(a));rank++;
                qr+=k<quotient;
                return;
            }
            z^=times(row[k],a);
        }
    }
    void orbit(u32 p){
        for(int i=0;i<12;i++){add(square(p));p=next_form(p);}
    }
    u64 key(){
        u64 h=0x9e3779b97f4a7c15ULL;
        for(int k=quotient-1;k>=0;k--)if(row[k]){
            row[k]&=truncation;
            for(int j=0;j<k;j++)if(row[j]){
                int a=coord(row[j],k);
                if(a)row[j]^=times(row[k],a);
            }
            h=(h^u64(row[k]))*0xd6e8feb86659fd93ULL;
            h=(h^u64(row[k]>>64))*0x94d049bb133111ebULL;
        }
        return h;
    }
};
// In the untwisted case the action has order 12. Its three generalized
// eigenspaces have cyclic chain length at most four. If two projected orbit
// spans intersect in dimension >=12-k they share at least 4-k dimensions
// in each character. In a cyclic Jordan chain the tail of a given dimension
// is unique. Hashing it is a necessary filter, with full checks on collisions.
struct ChainKeys{
    u64 key[5]{};
    bool valid[5]{};
    ChainKeys(u32 p,int loss,int maxpartner){
        U z[12];
        for(int i=0;i<12;i++){
            z[i]=square(p)&truncation;
            p=next_form(p);
        }
        U tail[3][4]{};
        int length[3]{};
        for(int a=1;a<=3;a++){
            U y[4];
            for(int j=0;j<4;j++)y[j]=z[j]^times(z[j+4],inv(a))^times(z[j+8],a);
            for(int k=0;k<4;k++){
                if(!y[0])break;
                tail[a-1][length[a-1]++]=y[0];
                for(int j=0;j<3-k;j++)y[j]=y[j+1]^times(y[j],a);
            }
        }
        for(int other=0;other<=maxpartner;other++){
            int gap=loss+other;
            if(!gap)continue;
            int needed=4-gap;
            if(needed<0)throw runtime_error("invalid gap");
            if(*min_element(length,length+3)<needed)continue;
            Span small;
            for(int j=0;j<3;j++)for(int k=0;k<needed;k++)small.add(tail[j][length[j]-1-k]);
            if(small.qr!=3*needed)throw runtime_error("invalid Jordan chains");
            key[gap]=small.key();
            valid[gap]=true;
        }
    }
};
int main(int argc,char** argv){
    const bool all_short=argc<2||string(argv[1])=="all";
    int N;cin>>N;
    if(N<15||N>60)return 2;
    quotient=78-N-12;
    truncation=(U(1)<<(quotient*2))-1;
    for(int k=0;k<2;k++){
        u32 col[12];
        for(auto& c:col)cin>>c;
        for(int i=1;i<4096;i++)T[k][i]=T[k][i&(i-1)]^col[countr_zero(u32(i))];
    }
    for(U& v:Q)v=read_word();
    for(int i=0;i<4;i++)for(int x=0;x<64;x++)single[i][x]=direct(x<<(6*i));
    for(int i=0;i<4;i++)for(int j=i+1;j<4;j++)for(int t=0;t<4096;t++){
        int a=t&63,b=t>>6;
        crosses[i][j][t]=direct((a<<(6*i))|(b<<(6*j)))^single[i][a]^single[j][b];
    }
    vector<bool> seen(1<<24);
    map<int,int> sizes;
    map<pair<int,int>,u64> hist;
    vector<pair<u64,u32>> full;
    vector<pair<u32,int>> records;
    vector<pair<u32,u32>> survivors;
    vector<u32> exceptions;
    u64 points=0,short_points=0,long_count=0,alone=0;
    for(u32 p=1;p<(1<<24);p++){
        if(seen[p]||coord(p,low(p))!=1)continue;
        u32 t=p;int d=0;Span r;
        do{
            u32 u=norm(t);
            if(seen[u])throw runtime_error("duplicate form");
            seen[u]=true;
            r.add(square(t));t=next_form(t);d++;
            if(d>12)throw runtime_error("wrong projective action");
        }while(norm(t)!=p);
        sizes[d]++;points+=d;
        if(d<12){
            if(all_short&&r.rank)throw runtime_error("short orbit survived quotient");
            short_points+=d;
            continue;
        }
        if((long_count&1023)==0 && direct(p)!=square(p))throw runtime_error("polarization failed");
        long_count++;
        hist[{r.rank,r.qr}]++;
        if(r.rank-r.qr==12)alone++;
        if(r.rank!=r.qr)exceptions.push_back(p);
        if(!all_short&&r.qr>=8)records.emplace_back(p,r.rank-r.qr);
        if(r.qr==12)full.emplace_back(r.key(),p);
    }
    if(points!=5592405)throw runtime_error("wrong projective count");
    sort(full.begin(),full.end());
    u64 checks=0,passes=0,max_group=0;
    u32 a=0,b=0;
    for(size_t i=0,j;i<full.size();i=j){
        j=i+1;
        while(j<full.size()&&full[j].first==full[i].first)j++;
        max_group=max<u64>(max_group,j-i);
        for(size_t u=i;u<j;u++)for(size_t v=u+1;v<j;v++){
            checks++;Span r;
            r.orbit(full[u].second);r.orbit(full[v].second);
            if(r.rank-r.qr==12){
                if(!passes){a=full[u].second;b=full[v].second;}
                if(!all_short)survivors.emplace_back(full[u].second,full[v].second);
                passes++;
            }
        }
    }
    u64 extra_checks=0;
    if(!all_short){
        int maxloss=0;
        for(auto [k,v]:hist)maxloss=max(maxloss,k.first-k.second);
        if(maxloss>2)throw runtime_error("unexpected rank loss");
        vector<pair<u64,u32>> bucket[3][3];
        for(auto [p,loss]:records){
            ChainKeys x(p,loss,maxloss);
            for(int other=0;other<=maxloss;other++){
                int gap=loss+other;
                if(gap&&x.valid[gap])bucket[loss][other].emplace_back(x.key[gap],p);
            }
        }
        for(int u=0;u<=maxloss;u++)for(int v=u;v<=maxloss;v++){
            if(!u&&!v)continue;
            auto& A=bucket[u][v];auto& B=bucket[v][u];
            sort(A.begin(),A.end());if(u!=v)sort(B.begin(),B.end());
            size_t pos=0;
            for(auto [key,p]:A){
                while(pos<B.size()&&B[pos].first<key)pos++;
                for(size_t j=pos;j<B.size()&&B[j].first==key;j++){
                    u32 q=B[j].second;
                    if(u==v&&p>=q)continue;
                    extra_checks++;
                    Span r;r.orbit(p);r.orbit(q);
                    if(r.rank-r.qr==12)survivors.emplace_back(p,q);
                }
            }
        }
    }
    cout<<"{\"projective_points\":"<<points<<",\"short_points\":"<<short_points
        <<",\"long_orbits\":"<<long_count<<",\"total_long_pairs\":"<<long_count*(long_count-1)/2
        <<",\"exceptional_orbits\":"<<exceptions.size()<<",\"single_long_survivors\":"<<alone
        <<",\"max_regular_group\":"<<max_group<<",\"regular_pairs_tested\":"<<checks
        <<",\"regular_pairs_surviving\":"<<passes<<",\"example\":["<<a<<","<<b<<"],\"ranks\":{";
    bool first=true;
    for(auto [k,v]:hist){
        cout<<(first?"":",")<<"\""<<k.first<<"/"<<k.second<<"\":"<<v;first=false;
    }
    cout<<"},\"orbit_counts\":{";
    first=true;
    for(auto [k,v]:sizes){
        cout<<(first?"":",")<<"\""<<k<<"\":"<<v;first=false;
    }
    cout<<"},\"exceptional_pairs_tested\":"<<extra_checks<<",\"candidate_pairs\":[";
    first=true;
    for(auto [p,q]:survivors){cout<<(first?"":",")<<"["<<p<<","<<q<<"]";first=false;}
    cout<<"]}\n";
}
