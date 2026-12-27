// SPDX-License-Identifier: Apache-2.0
#define LIBRARY_ONLY
#include "kernel.cpp"
int main(){
    const int m=7,h=26,f=7,g=4,a=9-m,b=h-m,L=36,frac=L-18;
    std::vector<uint16_t> addr(MAX_X);
    std::vector<U> word(MAX_X);
    for(I x=1;x<=MAX_X;x++){
        int k=norm(x); I n=x<<(2*k);
        I q=root(n<<f,f,h);
        I d=2*(q>>b)+1;
        addr[x-1]=(k<<m)|((q>>b)&((1<<m)-1));
        I D=d*(2*q+1);
        I t=(1LL<<b)-2*(q&((1LL<<b)-1))-1;
        I R=t*(1LL<<g);
        I y=R<0?-1:0;
        for(int j=0;j<frac;j++){
            I A=scale(D,a+g-19-j);
            R=sx(R+(R>=0?-A:A),b+g+2-j);
            y=y*2+(R>=0);
        }
        word[x-1]=(U(y)<<k)&((1ULL<<L)-1);
    }
    auto F=fopen("split.raw","wb"),G=fopen("split_addr.raw","wb");
    if(!F||!G)return 2;
    fwrite(word.data(),8,MAX_X,F);fwrite(addr.data(),2,MAX_X,G);
    fclose(F);fclose(G);
}
