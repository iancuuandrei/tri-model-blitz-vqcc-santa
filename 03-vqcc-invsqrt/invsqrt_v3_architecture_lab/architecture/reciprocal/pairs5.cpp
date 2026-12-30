// Exact two-decision updates. Each transition keeps one sign and one test bit.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <algorithm>
using u64=uint64_t;
using wide=__uint128_t;
inline int B(int c,int a){
    u64 y=(c<<15)-a;
    wide v=wide(c)*c*c*c<<30;
    return int((v+y*y-1)/(y*y));
}
int main(int argc,char**argv){
    assert(argc==2);
    FILE*f=fopen(argv[1],"rb");assert(f);
    int sx[4]={0,4194301,1527887,1600561};
    int hits[10]={},peak[10]={};
    int recovered=0,passed=0;
    for(int x=1;x<=3133452;x++){
        int32_t row[6];assert(fread(row,4,6,f)==6);
        int q=row[2],k=row[3],n=x<4?sx[x]:x<<(k*2),c=(2*q+1)<<4;
        int a=0,base=c*c,r=n-base,log=0;
        for(int p=0;p<10;++p){
            int h=1<<(19-2*p),neg=r<0,s=1-2*neg;
            int y=B(c,a+s*h);
            int z=neg?~r:r;
            int far=z>=s*(y-base);
            hits[p]+=far;
            a+=s*(1+2*far)*(h>>1);
            int next=B(c,a);
            r+=base-next;base=next;
            peak[p]=std::max(peak[p],std::max(r,-r-1));
            log=(log<<2)|(neg<<1)|far;
        }
        // Only the recorded digits, the retained q and final sign enter the inverse.
        assert(r==-1||r==0);
        int result=-a-(r>=0);
        assert((result^(k==9?3:k==8?1:0))==row[0]);passed++;
        int finalSign=r<0;
        a=-result-(1-finalSign);r=-finalSign;base=B(c,a);
        for(int p=9;p>=0;--p){
            int h=1<<(19-2*p),neg=(log>>1)&1,s=1-2*neg,far=log&1;
            a-=s*(1+2*far)*(h>>1);
            int back=B(c,a);
            r+=base-back;base=back;
            assert((r<0)==neg);
            // Direction and outer/inner choice are recovered by adjacent
            // sign digits of the integer D, hence no extra history tape.
            int first=p==0?1-((result>>20)&1):((result>>(20-2*p))&1);
            int second=(result>>(19-2*p))&1;
            assert(first==neg&&far==(first==second));
            log>>=2;
        }
        assert(a==0&&r==n-c*c&&log==0);recovered++;
    }
    fclose(f);
    printf("{\"matched\":%d,\"inverse_ok\":%d,\"pairs\":[",passed,recovered);
    for(int p=0;p<10;++p)printf("%s{\"p\":%d,\"outer\":%d,\"peak\":%d}",p?",":"",p,hits[p],peak[p]);
    puts("]}");
}

