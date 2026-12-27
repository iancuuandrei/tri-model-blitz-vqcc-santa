// SPDX-License-Identifier: Apache-2.0
// Exact quotient phase. For each denominator, qubits are affine forms in
// the two numerators, classical bits are linear forms in the masks and HMR
// outcomes. A matrix holds every coefficient of their relative sign.
#include <bit>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
using namespace std;
using Q=uint32_t;
using Bits=bitset<85>;
enum Code {ZERO,FLIP,X,CX,CCX,R,HMR,Z,CZ,SWAP};
struct Op{Code c;int x=0,y=0,z=0,m=-1;};
int mul(int x,int y){
 int z=0;
 for(;y;y>>=1){if(y&1)z^=x;x*=2;if(x>=4096)x^=0x1053;}return z;
}
int invert(int x){
 int v=1;
 for(int k=4094;k;k>>=1){if(k&1)v=mul(v,x);x=mul(x,x);}
 return v;
}
inline Q product(Q x,Q y){
 if(x==y)return x;
 if(x<2)return x?y:0;
 if(y<2)return y?x:0;
 // An unexpected nonlinear numerator would invalidate this representation.
 abort();
}
int main(int argc,char**argv){
 assert(argc==2);ifstream f(argv[1]);assert(f);
 vector<Op> ops;int charged=0;
 string labels[]={"BIT_STORE0","BIT_INVERT","X","CX","CCX","R","HMR","Z","CZ","SWAP"};
 for(string line;getline(f,line);){
   string name,t;istringstream input(line);
   if(!(input>>name)||name=="APPEND_TO_REGISTER"||name=="REGISTER")continue;
   int c=find(begin(labels),end(labels),name)-begin(labels);assert(c<10);
   Op op{Code(c)};int n=0;if(c==CCX)charged++;
   while(input>>t){
     if(t=="if"){input>>t;assert(t[0]=='b');op.m=stoi(t.substr(1));break;}
     assert(t.size()>1&&(t[0]=='b'||t[0]=='q'));
     int a=stoi(t.substr(1));assert(a>=0&&a<(t[0]=='b'?37:48));
     (n==0?op.x:n==1?op.y:op.z)=a;n++;
   }
   assert((op.m>=0)==(c==FLIP||c==Z||c==CZ));
   ops.push_back(op);
 }
 assert(charged==77);
 for(int den=0;den<4096;den++){
   Q q[48]{};Bits b[37]{},phi[25]{};int m=0;
   for(int i=0;i<12;i++)q[i]=den>>i&1;
   for(int i=0;i<24;i++){q[i+12]=Q(2)<<i;b[i].set(i);}
   auto phase=[&](Q l,Bits const& v){for(;l;l&=l-1)phi[countr_zero(l)]^=v;};
   for(const auto &[op,x,y,z,k]:ops){
    switch(op){
     case ZERO:b[x].reset();break;
     case FLIP:b[x]^=b[k];break;
     case X:q[x]^=1;break;
     case CX:q[y]^=q[x];break;
     case CCX:q[z]^=product(q[x],q[y]);break;
     case R:assert(!q[x]);break;
     case HMR:assert(m<61);b[y].reset();b[y].set(24+m++);phase(q[x],b[y]);q[x]=0;break;
     case Z:phase(q[x],b[k]);break;
     case CZ:phase(product(q[x],q[y]),b[k]);break;
     case SWAP:swap(q[x],q[y]);break;
    }
   }
   assert(m==61&&phi[0].none());
   for(int i=0;i<12;i++)assert(q[i]==Q(den>>i&1));
   for(int i=36;i<48;i++)assert(!q[i]);
   int inv=invert(den);assert(mul(inv,den)==int(den!=0)&&(!den?inv==0:true));
   for(int i=0;i<24;i++){
     assert(q[12+i]==(Q(2)<<i));
     assert(b[i]==(Bits(1)<<i));
     Bits expected=Bits(mul(inv,1<<(i%12)))<<(12*(i/12));
     assert(phi[i+1]==expected);
   }
 }
 cout<<"denominators=4096 numerator_bits=24 mask_bits=24 HMR_bits=61 charged="<<charged
     <<" checked_phase_coefficients="<<4096*25*85<<" dirty=0 wrong=0 phase_nonzero=0"<<endl;
}