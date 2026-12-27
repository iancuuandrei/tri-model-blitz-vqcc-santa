// SPDX-License-Identifier: Apache-2.0
// Test whether the 30 nonsign outputs can be spanned by 94 or 95 paired
// terms. The two independent cross-bit sign products are charged separately.
#define main initial_program
#include "relation.cc"
#undef main
int main(int argc,char**argv){
    int trials=argc==2?atoi(argv[1]):16;
    System s(532);
    for(int t=0;t<trials;t++){
        for(int i=0;i<14;i++)s.addrow(i,s.rng()&((1ull<<s.r)-1));
        s.pairs(14);
        for(int i=14;i<22;i++){
            s.improve(i,i<17?16:(i==17?21:18));
            if(i==17||i==19||i==21){
                cout<<t<<" "<<i+1<<" "<<s.points.size();
                for(auto &p:s.points)cout<<" "<<p.a<<" "<<p.b<<" "<<p.c;
                cout<<endl;
            }
        }
    }
}
