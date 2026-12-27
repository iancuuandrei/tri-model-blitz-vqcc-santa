// Exhaustive support enumeration for orbits.py. A support succeeds iff all
// multiplication slices belong to its span of symmetric outer products.
#include <bit>
#include <array>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdint>
#include <stdexcept>
using namespace std;
using U=__uint128_t;
using Count=uint64_t;
U read_word(istream& in){
    string s;if(!(in>>s))throw runtime_error("truncated orbit input");
    U z=0;
    for(char a:s){if(a<'0'||a>'9')throw runtime_error("bad integer");z=z*10+(a-'0');}
    return z;
}
inline int low(U v){return uint64_t(v)?countr_zero(uint64_t(v)):64+countr_zero(uint64_t(v>>64));}
template<int B>struct Mat{
    U row[80]{};
    int used[80]{},rank=0;
    static inline U times(U x,int a){
        if constexpr(B==1)return x;
        if(a==1)return x;
        U h=x&0xaaaaaaaaaaaaaaaaULL;
        U t=((x&0x5555555555555555ULL)<<1)^h^(h>>1);
        return a==2?t:t^x;
    }
    inline U reduce(U x)const{
        while(x){
            int d=low(x)/B;
            if(!row[d])break;
            x^=times(row[d],int(x>>(B*d))&((1<<B)-1));
        }
        return x;
    }
    inline void add(U x){
        x=reduce(x);
        if(!x)return;
        int d=low(x)/B,z=int(x>>(B*d))&((1<<B)-1);
        row[d]=times(x,z==1?1:5-z);
        used[rank++]=d;
    }
    inline void reset(int base){while(rank>base)row[used[--rank]]=0;}
    inline bool contains(const vector<U>& wanted)const{
        for(U x:wanted)if(reduce(x))return false;
        return true;
    }
};
struct Orbit{int id;vector<U> v,p,e;};
template<int B>struct Test{
    int n,R;
    Mat<B> S;
    Mat<1> E,P;
    vector<Orbit> big,small;
    vector<U> W,wp,we;
    vector<int> picked,first_hit;
    Count long_sets=0,passed_e=0,passed_p=0,supports=0,tested=0,hits=0;
    vector<Count> combos;
    void read(istream& in){
        int num;in>>n>>R>>num;
        if(n*B!=12||R>60||R<1||num<1)throw runtime_error("bad problem size");
        for(int i=0;i<n;i++)W.push_back(read_word(in));
        if constexpr(B==1){
            for(int i=0;i<n;i++)wp.push_back(read_word(in));
            for(int i=0;i<2;i++)we.push_back(wp[i]^wp[i+1]^wp[i+2]);
            for(U v:wp)P.add(v);
            for(U v:we)E.add(v);
            if(P.rank!=4||E.rank!=2)throw runtime_error("invalid normal basis projection");
            P.reset(0);E.reset(0);
        }
        for(int i=0;i<num;i++){
            int len;if(!(in>>len)||len<1||n%len)throw runtime_error("orbit length");
            Orbit u{i,{},{},{}};
            for(int j=0;j<len;j++)u.v.push_back(read_word(in));
            if(len==n){
                if constexpr(B==1){
                    for(int j=0;j<4;j++)u.p.push_back(u.v[j]^u.v[j+2]^u.v[j+6]^u.v[j+8]);
                    for(int j=0;j<2;j++)u.e.push_back(u.p[j]^u.p[j+1]^u.p[j+2]);
                }
                big.push_back(u);
            }else small.push_back(u);
        }
        combos.assign(R+1,0);combos[0]=1;
        for(auto& o:small){
            int d=o.v.size();
            for(int t=R;t>=d;t--)combos[t]+=combos[t-d];
        }
        for(int t=1;t<=R;t++)combos[t]+=combos[t-1];
    }
    void shorts(int pos,int rem){
        tested++;
        if(S.rank>=n && S.contains(W)){
            if(!hits++)first_hit=picked;
        }
        for(int i=pos;i<int(small.size());i++){
            int len=small[i].v.size();
            if(len>rem)continue;
            int base=S.rank;
            for(U v:small[i].v)S.add(v);
            picked.push_back(small[i].id);
            shorts(i+1,rem-len);
            picked.pop_back();S.reset(base);
        }
    }
    vector<int> index;
    void longs(int pos,int rem){
        long_sets++;
        supports+=combos[rem];
        if(E.contains(we)){
            passed_e++;
            for(int k:index)for(U v:big[k].p)P.add(v);
            if(P.contains(wp)){
                passed_p++;
                for(int k:index)for(U v:big[k].v)S.add(v);
                shorts(0,rem);
                S.reset(0);
            }
            P.reset(0);
        }
        if(rem<n)return;
        for(int i=pos;i<int(big.size());i++){
            int base=E.rank;
            for(U v:big[i].e)E.add(v);
            index.push_back(i);picked.push_back(big[i].id);
            longs(i+1,rem-n);
            picked.pop_back();index.pop_back();E.reset(base);
        }
    }
    void run(istream& in){
        read(in);
        longs(0,R);
        cout<<"{\"long_orbit_subsets\":"<<long_sets<<",\"passed_E\":"<<passed_e
            <<",\"passed_P\":"<<passed_p<<",\"total_supports_including_empty\":"<<supports
            <<",\"unpruned_supports\":"<<tested<<",\"hits\":"<<hits<<",\"support\":[";
        for(size_t i=0;i<first_hit.size();i++)cout<<(i?",":"")<<first_hit[i];
        cout<<"]}\n";
    }
};
int main(int argc,char** argv){
    if(argc!=2)return 2;
    ifstream in(argv[1]);int b;
    if(!(in>>b))return 1;
    if(b==1)Test<1>{}.run(in);
    else if(b==2)Test<2>{}.run(in);
    else return 1;
}
