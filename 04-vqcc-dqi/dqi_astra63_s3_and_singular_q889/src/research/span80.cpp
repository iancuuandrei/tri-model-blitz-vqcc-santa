// SPDX-License-Identifier: Apache-2.0
// Enumerate every nonzero binary rank <= 2 matrix in the 80-space.
// Smallest two nonzero elements give a unique basis of each binary plane.
#include <cstdint>
#include <bit>
#include <iostream>
#include <vector>
#include <array>
#include <cassert>
using namespace std;
using U=uint64_t;
U rems[4096][12];
int main(){
    for(int j=0;j<12;j++)for(int k=0;k<12;k++)cin>>rems[1<<j][k];
    assert(cin);
    for(int i=1;i<4096;i++)if(i&(i-1))for(int j=0;j<12;j++)rems[i][j]=rems[i&(i-1)][j]^rems[i&-i][j];
    int n=0;
    for(int a=1;a<4096;a++)for(int b=a+1;b<4096;b++)if(b<(a^b)){
        ++n;
        U tab[64]={};unsigned pos[64]={};
        unsigned ker[24]={};int len=0;
        for(int i=0;i<24;i++){
            U v=i<12?rems[a][i]:rems[b][i-12];unsigned u=1u<<i;
            while(v){
                int k=countr_zero(v);
                if(!tab[k]){tab[k]=v;pos[k]=u;break;}
                v^=tab[k];u^=pos[k];
            }
            if(!v)ker[len++]=u;
        }
        // A rank-one matrix may be seen in more than one such plane.
        for(unsigned j=1;j<(1u<<len);j++){
            unsigned s=0;
            for(unsigned x=j;x;x&=x-1)s^=ker[countr_zero(x)];
            cout<<a<<' '<<b<<' '<<(s&4095)<<' '<<(s>>12)<<'\n';
        }
    }
    assert(n==4095*4094/6);
}
