// SPDX-License-Identifier: Apache-2.0
#include <vector>
#include <array>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
using I=int64_t;
struct Bin{int n,b,k,x,rank;};
constexpr int N=3133452;
int lead(int x){return 31-__builtin_clz(x);}
int exp4(int x){return (21-lead(x))/2;}
int midpoint(int n,int p){return (n>>p<<p)+(1<<(p-1));}
vector<int> centers(int count){
    if(count==0)return {4,6,8};
    if(count==-1)return {4,8,16};
    if(count==-2)return {4,6,8,12,16};
    if(count==1)return {10};
    if(count==2)return {6,12};
    if(count==4)return {5,7,10,14};
    if(count==8)return {4,5,6,7,8,10,12,15};
    return {};
}
int which(int n,const vector<int>& c){
    int i=0;
    while(i+1<(int)c.size() && I(n)*(c[i]+c[i+1])>I(1<<19)*c[i]*c[i+1])++i;
    return i;
}
int main(){
    FILE* f=fopen("intervals.csv","w");
    fprintf(f,"family,bits_delta,bits_n,frac,worst_rel_offset,max_error_in_tolerances,worst_x,above_tolerance,in_bin_equal_adjacent,in_bin_reversals,first_pair_x1,first_pair_x2,max_integer_z\n");
    for(int count:{0,-1,-2,1,2,4,8,1009,1010,1011,1012,1013,1014,1015,1016}){
        vector<int> c=centers(count);
        vector<Bin> domain(N);
        double maxoffset=0;
        for(int x=1;x<=N;x++){
            int k=exp4(x),n=x<<(k*2),i=c.empty()?n>>(count-1000):which(n,c),b=c.empty()?midpoint(n,count-1000):c[i]<<18;
            domain[x-1]={n,b,k,x,i};
            maxoffset=max(maxoffset,fabs(double(n-b)/b));
        }
        // d and n are rounded at fixed binary positions. d drops low bits of |n-B|
        // relative to a whole family, while n drops low bits of a 22-bit word.
        int maxd=0;
        for(auto w:domain)maxd=max(maxd,abs(w.n-w.b));
        int dw=lead(maxd)+1;
        vector<array<int,3>> tests={{22,22,0},{22,22,1},{22,22,2},{22,22,3},{22,22,5},{22,22,7},{10,10,7},{11,11,7},{12,12,7},{22,10,7},{22,12,7},{12,22,7},{16,16,7},{18,18,7},{20,20,7},{21,21,7}};
        for(auto test:tests){
            int db=test[0],nb=test[1],fr=test[2],dropd=max(0,dw-db),dropn=22-nb;
            int equal=0,reverse=0,bad=0,at=0,x1=0,x2=0;
            I maxz=0,lastz=0;
            double worst=-1;
            for(auto w:domain){
                I d=abs(w.n-w.b),n=w.n;
                if(dropd)d=((d+(1<<(dropd-1)))>>dropd)<<dropd;
                if(dropn)n=((n+(1<<(dropn-1)))>>dropn)<<dropn;
                I z=(I(2*w.b-w.n)<<fr)+(((d*d)<<fr)+n/2)/n;
                maxz=max(maxz,z);
                if(w.x>1 && domain[w.x-2].k==w.k && domain[w.x-2].rank==w.rank){
                    if(z==lastz){if(!x1){x1=w.x-1;x2=w.x;}equal++;}
                    if(z>lastz)reverse++;
                }
                lastz=z;
                double e=abs(sqrt(double(w.n)*double(z)/ldexp(double(w.b)*w.b,fr))-1)*16777216;
                if(e>worst){worst=e;at=w.x;}
                bad+=e>1;
            }
            fprintf(f,"%d,%d,%d,%d,%.12g,%.12g,%d,%d,%d,%d,%d,%d,%lld\n",count,db,nb,fr,maxoffset,worst,at,bad,equal,reverse,x1,x2,(long long)(maxz>>fr));
        }
        fflush(f);
    }
    fclose(f);
}
