// SPDX-License-Identifier: Apache-2.0
// Integer XOR cross-correlations of two disjoint supports. 
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <cstdlib>
using I=int64_t;
using U=uint32_t;
void fw(I* a, int n) {
    if(n==1) return;
    if(n<=4096){
        for(int s=1;s<n;s*=2)for(int j=0;j<n;j+=s*2)for(int i=j;i<j+s;++i){
            I x=a[i],y=a[i+s];a[i]=x+y;a[i+s]=x-y;
        }
        return;
    }
    int s=n/2;
    fw(a,s);fw(a+s,s);
    for(int i=0;i<s;++i){I x=a[i],y=a[i+s];a[i]=x+y;a[i+s]=x-y;}
}
int main(int argc,char**argv){
    assert(argc==4);
    int m=std::atoi(argv[2]), n=1<<m, cat=std::atoi(argv[3]);
    FILE* f=fopen(argv[1],"rb"); assert(f);
    std::vector<I> a(n),b(n);
    U v;int count=0;
    while(fread(&v,4,1,f)){
        if(int(v>>(m+1))!=cat)continue;
        int j=(v>>1)&(n-1);
        assert(a[j]==0);
        a[j]=1;b[j]=v&1?-1:1;
        count++;
    }
    fclose(f);
    fw(a.data(),n);fw(b.data(),n);
    for(int j=0;j<n;j++){
        I p=a[j]*a[j],q=b[j]*b[j];
        a[j]=p+q;b[j]=p-q;
    }
    fw(a.data(),n);fw(b.data(),n);
    int bad=0, miss=0;I ml=INT64_MAX;
    for(int j=1;j<n;j++){
        assert(a[j]>=0&&b[j]>=0&&a[j]%(2*n)==0&&b[j]%(2*n)==0);
        if(!a[j]||!b[j]){
            if(bad<35)printf("bad %d %lld %lld\n",j,(long long)(a[j]/(4*n)),(long long)(b[j]/(4*n)));
            bad++;
            if(!a[j]&&!b[j])miss++;
        }else ml=std::min(ml,std::min(a[j],b[j]));
    }
    printf("m %d block %d rows %d bad %d empty %d min_nonzero_pairs %lld\n",m,cat,count,bad,miss,(long long)(ml/(4*n)));
}
