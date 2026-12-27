// SPDX-License-Identifier: Apache-2.0
#include "pack.hpp"
int main(int argc,char** argv){
    if(argc<6)return 1;
    auto p=load(argv[1],argv[2]);Puzzle& q=p.at(atoi(argv[4])-1);
    Dag d(q,q.prog);Rng rng;Pack s(d,rng);
    int l=atoi(argv[5]);int left=0,right=d.cost();
    if(argc>7)left=atoi(argv[6]),right=atoi(argv[7]);
    for(int k=0;k<8;k++)for(int rev=0;rev<2;rev++){
        int a=max(0,left-k*12),b=min(d.cost(),right+k*12);Program ans;
        bool ok=s.run(ans,a,b,rev,l,k>1?12*k:0);
        cout<<q.id<<" range=["<<a<<","<<b<<") reverse="<<rev<<" states="<<s.visits<<" maxdepth="<<s.maxdepth<<" fit="<<ok<<endl;
        if(ok&&ans.size()<q.prog.size()){
            Dag check(q,ans);q.raw=encode(q,ans);
            ofstream csv(argv[3],ios::binary);csv<<"id,program\n";
            for(auto& row:p)csv<<row.raw<<'\n';
            return 0;
        }
    }
}

