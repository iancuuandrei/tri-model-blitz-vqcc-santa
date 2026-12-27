// SPDX-License-Identifier: Apache-2.0
// List all rank <=2 matrices formed as nontrivial sums of up to three
// independent cross matrices. Packed at 128 bits to cover Hankel(3).
#include <vector>
#include <array>
#include <string>
#include <iostream>
#include <cstdint>
#include <cassert>
#include <iomanip>
using namespace std;
struct Bits {
    uint64_t a=0,b=0;
    bool operator==(const Bits&)const=default;
    bool bit(int i)const{return i<64?(a>>i)&1:(b>>(i-64))&1;}
    Bits operator^(Bits v)const{return {a^v.a,b^v.b};}
};
Bits read_bits() {
    string s;cin>>s; assert(s.size()==32);
    return {stoull(s.substr(16),nullptr,16),stoull(s.substr(0,16),nullptr,16)};
}
using Matrix=array<Bits,120>;
bool rank2(const Matrix& A,const Matrix& B,const Matrix& C,int m) {
    Bits a{},b{};
    for(int q=0;q<m;++q){
        auto x=A[q]^B[q]^C[q];
        if (x==Bits{}||x==a||x==b||x==(a^b)) continue;
        if(a==Bits{})a=x;
        else if(b==Bits{})b=x;
        else return false;
    }
    return true;
}
int main(){
    int n,m;cin>>n>>m;assert(n>0&&n<=512&&m>0&&m<=120);
    vector<Matrix> rows(n+1);
    for(int i=0;i<n;++i){
        auto a=read_bits(),b=read_bits(),c=read_bits(),d=read_bits();
        for(int j=0;j<m;++j)rows[i][j]=(a.bit(j)?d:Bits{})^(c.bit(j)?b:Bits{});
    }
    for(int i=0;i<n;++i)for(int j=0;j<i;++j){
        if(rank2(rows[i],rows[j],rows[n],m))cout<<j<<" "<<i<<"\n";
        for(int k=0;k<j;++k)
            if(rank2(rows[i],rows[j],rows[k],m))cout<<k<<" "<<j<<" "<<i<<"\n";
    }
}
