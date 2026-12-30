// Independent KMB payload reader, bit-parallel exact reachable-state replay.
#include <cstdint>
#include <vector>
#include <cstring>
#include <algorithm>
using namespace std;
using B=uint8_t;using U=uint64_t;
struct Op{int code,a,b,t;};
struct Row{U s[32]{};};
int sim(int n,int j,int nb,const B*src,const B*dst,const vector<Op>&ops,int omit,int append){
    vector<Row> v(128+nb);int pub=11+7*j,block=(n+63)/64;int hmr=0;
    for(int x=0;x<n;x++){
        U z=U(1)<<(x&63);
        for(int t=0;t<11;t++)if(x>>t&1)v[t].s[x>>6]|=z;
        for(int t=0;t<j*7;t++)if(src[x*j+t/7]>>(t%7)&1)v[11+t].s[x>>6]|=z;
    }
    for(int i=0;i<int(ops.size());i++){
        auto [c,a,b,t]=ops[i];if(i==omit)continue;
        if(c==80){
            if(a<pub||b!=hmr++||b>=nb)return 8;
            v[128+b]=v[a];v[a]=Row{};continue;
        }
        if(c==160||c==144){if(t>=hmr)return 16;t+=128;}
        U*o=v[t].s;const U*left=v[a].s,*right=v[b].s;
        if(c==17){for(int k=0;k<block;k++)o[k]=~o[k];}
        else if(c==33||c==144){for(int k=0;k<block;k++)o[k]^=left[k];}
        else{for(int k=0;k<block;k++)o[k]^=left[k]&right[k];}
    }
    if(hmr!=nb)return 32;
    if(append<=127 && append>=0)for(int k=0;k<block;k++)v[append].s[k]=~v[append].s[k]; // append X
    if(append==128)for(int k=0;k<block;k++)v[128].s[k]^=v[0].s[k];
    for(int q=pub;q<128+nb;q++)for(int k=0;k<block;k++){
        U z=v[q].s[k];if(k==block-1&&(n&63))z&=(1ull<<(n&63))-1;
        if(z)return q<128?2:4;
    }
    for(int x=0;x<n;x++){
        for(int t=0;t<11;t++)if(((v[t].s[x>>6]>>(x&63))^U(x>>t))&1)return 1;
        for(int t=0;t<7*j;t++)if(((v[11+t].s[x>>6]>>(x&63))^(dst[x*j+t/7]>>(t%7)))&1)return 3;
    }
    return 0;
}
extern "C" __declspec(dllexport) int replay(int n,int j,int nq,int nb,int count,int ccx,const B*data,const B*prev,const B*post,int*muts) {
    if(n>2048||nq>128||nb>5000||nb<1)return -1;
    auto read=[&](int size){U val=0;memcpy(&val,data,size);data+=size;return int(val);};
    if(read(8)!=1||read(8)!=count)return -2;
    const B*code=data;data+=count;
    const B*st[8];int rem[8];
    for(int k=0;k<8;k++){if(read(8)!=k+2)return -3;int len=read(8);rem[k]=len/4;st[k]=data;data+=len;}
    auto get=[&](int s){if(rem[s]--<=0)return -1;uint32_t val;memcpy(&val,st[s],4);st[s]+=4;return int(val);};
    vector<Op> ops;int first=-1,last=-1;ops.reserve(count);
    for(int i=0;i<count;i++){
        int c=code[i],a=0,b=0,t=0;
        switch(c){
            case 17:t=get(5);break;
            case 33:a=get(3);t=get(4);if(a==t)return -4;break;
            case 49:a=get(0);b=get(1);t=get(2);ccx--;if(first<0)first=i;if(a==b||b==t||a==t)return -5;break;
            case 80:a=get(5);b=get(6);break;
            case 144:a=get(5);t=get(7);break;
            case 160:a=get(3);b=get(4);t=get(7);last=i;if(a==b)return -6;break;
            default:return -7;
        }
        if(min(a,min(b,t))<0||a>=nq||b>=(c==80?nb:nq)||t>=(c>=144?nb:nq))return -8;
        ops.push_back({c,a,b,t});
    }
    for(int t:rem)if(t)return -9;
    if(ccx||first<0||last<0)return -10;
    for(int dir=0;dir<2;dir++){
        const B*src=dir?post:prev,*dst=dir?prev:post;
        int ok=sim(n,j,nb,src,dst,ops,-1,-1);
        if(ok)return 100+dir*10+ok;
        muts[6*dir+0]=sim(n,j,nb,src,dst,ops,-1,0);
        muts[6*dir+1]=sim(n,j,nb,src,dst,ops,-1,11);
        muts[6*dir+2]=sim(n,j,nb,src,dst,ops,-1,11+j*7);
        muts[6*dir+3]=sim(n,j,nb,src,dst,ops,-1,128);
        muts[6*dir+4]=sim(n,j,nb,src,dst,ops,first,-1);
        muts[6*dir+5]=sim(n,j,nb,src,dst,ops,last,-1);
    }
    return 0;
}



