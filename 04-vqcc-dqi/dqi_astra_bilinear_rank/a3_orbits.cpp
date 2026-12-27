// A3 symmetric GF(8)-Frobenius-stable supports. Input is a systematic
// multiplication subspace, in a normal basis. See README for the orbit filter.
#include <cstdint>
#include <bit>
#include <iostream>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <array>
#include <chrono>
using namespace std;
using U=__uint128_t;
using u32=uint32_t;
using u64=uint64_t;
constexpr U lowplanes(){
    U a=0;
    for(int i=0;i<36;i++)a|=U(1)<<(3*i);
    return a;
}
constexpr U m=lowplanes();
inline U twice(U x){
    U carry=(x>>2)&m;
    return ((x&(m|(m<<1)))<<1)^carry^(carry<<1);
}
inline U times(U x,int t){
    U y=twice(x);
    return ((t&1)?x:0)^((t&2)?y:0)^((t&4)?twice(y):0);
}
inline int low(U x){return (u64(x)?countr_zero(u64(x)):64+countr_zero(u64(x>>64)))/3;}
inline int coord(U x,int i){return (x>>(3*i))&7;}
constexpr int inv[8]={0,1,5,6,7,2,3,4};
inline u32 rotate8(u32 p){return ((p<<3)&0xffffff)|(p>>21);}
inline u32 norm(u32 x){
    int a=coord(x,low(x));
    return times(x,inv[a]);
}
U read_word(){
    string s;if(!(cin>>s))throw runtime_error("invalid input");
    U z=0;
    for(char c:s){
        if(c<'0'||c>'9')throw runtime_error("invalid integer");
        z=z*10+(c-'0');
    }
    return z;
}
struct Mat{
    U row[36]{};
    int rank=0;
    bool add(U v){
        while(v){
            int p=low(v),a=coord(v,p);
            if(!row[p]){
                row[p]=times(v,inv[a]);++rank;
                return true;
            }
            v^=times(row[p],a);
        }
        return false;
    }
    // Complete RREF before hashing. Exact equality of RREF implies equal
    // hashes. All collisions get an unfiltered full-span test.
    u64 key(){
        u64 h=0x9e3779b97f4a7c15ULL;
        for(int p=27;p>=0;p--)if(row[p]){
            for(int j=p-1;j>=0;j--)if(row[j]){
                int a=coord(row[j],p);
                if(a)row[j]^=times(row[p],a);
            }
            h=(h^u64(row[p]))*0xd6e8feb86659fd93ULL;
            h=(h^u64(row[p]>>64))*0x94d049bb133111ebULL;
        }
        return h;
    }
};
U lift[8][8]{};
inline U square_form(u32 p,bool project){
    U v=0;
    int k=0;
    for(int i=0;i<8;i++){
        int a=coord(p,i);
        for(int j=i+1;j<8;j++){
            v|=times(a,coord(p,j))<<(k*3);
            k++;
        }
    }
    for(int i=0;i<8;i++){
        int a=coord(p,i),d=times(a,a);
        v^=project?lift[i][d]:U(d)<<(84+i*3);
    }
    return v;
}
inline u64 signature(u32 p,int& dim){
    U x[8];Mat r;
    for(int i=0;i<8;i++){
        x[i]=square_form(p,true);
        p=rotate8(p);
        r.add(x[i]);
    }
    dim=r.rank;
    if(dim<7||dim>8)throw runtime_error("unexpected quotient dimension");
    // Unique six-dimensional invariant subspace of the cyclic image.
    for(int t=0;t<dim-6;t++)for(int j=0;j<7-t;j++)x[j]^=x[j+1];
    Mat sub;
    for(int i=0;i<6;i++)sub.add(x[i]);
    if(sub.rank!=6)throw runtime_error("broken cyclic projection");
    return sub.key();
}
bool success(u32 p,u32 q){
    Mat r;
    for(int i=0;i<8;i++){
        r.add(square_form(p,false));p=rotate8(p);
        r.add(square_form(q,false));q=rotate8(q);
    }
    for(int i=0;i<8;i++)if(r.add(lift[i][1]^(U(1)<<(84+3*i))))return false;
    return true;
}
int main(){
    for(int i=1;i<8;i++)if(times(i,inv[i])!=1)throw runtime_error("GF8 table mismatch");
    for(int i=0;i<8;i++){
        U z=read_word();
        if(z>>84)throw runtime_error("invalid multiplication slice");
        for(int t=0;t<8;t++)lift[i][t]=times(z,t);
    }
    vector<pair<u64,u32>> all;
    int dims[9]{};
    u64 proj=0,short_points=0;
    for(u32 p=1;p<(1u<<24);p++){
        if(coord(p,low(p))!=1)continue;
        proj++;
        u32 v=p;bool least=true,short_orbit=false;
        for(int i=1;i<8;i++){
            v=rotate8(v);
            u32 u=norm(v);
            if(u<p)least=false;
            if(u==p){short_orbit=true;break;}
        }
        if(short_orbit){short_points++;continue;}
        if(!least)continue;
        int d;auto key=signature(p,d);dims[d]++;
        all.emplace_back(key,p);
    }
    if(proj!=2396745||short_points!=585||all.size()!=299520)throw runtime_error("wrong projective counts");
    sort(all.begin(),all.end());
    u64 pairs=0,hits=0,max_group=0;
    u32 a=0,b=0;
    for(size_t i=0,j;i<all.size();i=j){
        j=i+1;while(j<all.size()&&all[j].first==all[i].first)j++;
        max_group=max<u64>(max_group,j-i);
        for(size_t u=i;u<j;u++)for(size_t v=u+1;v<j;v++){
            pairs++;
            if(success(all[u].second,all[v].second)){
                if(!hits){a=all[u].second;b=all[v].second;}
                hits++;
            }
        }
    }
    cout<<"{\"projective_points\":"<<proj<<",\"short_points\":"<<short_points
        <<",\"long_orbits\":"<<all.size()<<",\"qrank_7\":"<<dims[7]<<",\"qrank_8\":"<<dims[8]
        <<",\"total_long_pairs\":"<<u64(all.size())*(all.size()-1)/2
        <<",\"max_key_group\":"<<max_group<<",\"unpruned_pairs\":"<<pairs
        <<",\"hits\":"<<hits<<",\"support\":["<<a<<","<<b<<"]}\n";
}
