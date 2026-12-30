// SPDX-License-Identifier: Apache-2.0
#include "../common/dataset.hpp"
#include <random>
#include <map>
#include <set>
#include <algorithm>
namespace r38 { int bound18(const Term*,int);int deep18(const Term*,int,Term*); }
using namespace r38;
static void check(const Term* in,int k,const Term* out,int n){
    assert(n>=0&&n<k&&same(in,k,out,n));
    for(int i=0;i<n;++i)for(U x:out[i].m)assert(x&&x<4096);
}
int main(int argc,char**argv){
    assert(argc==3);
    std::mt19937_64 rnd(3839337);
    int known=0,hit=0;
    for(int k=15;k<=18;++k)for(int trial=0;trial<150;++trial){
        Term a[18]{},o[18]{};
        for(int i=0;i<k;++i)for(auto& x:a[i].m)x=1+rnd()%4095;
        auto p=a[k-3],q=a[k-2];
        if(p.m[0]!=q.m[0]&&p.m[1]!=q.m[1]&&p.m[2]!=q.m[2]){
            a[k-3].m[0]^=q.m[0];a[k-2].m[2]^=p.m[2];a[k-1]={{q.m[0],p.m[1]^q.m[1],p.m[2]}};
        }else a[k-1]=q;
        assert(bound18(a,k)!=PROVED);++known;int n=deep18(a,k,o);
        if(n>=0){check(a,k,o,n);++hit;}
    }
    auto ps=read_parents(argv[1]);assert(ps.size()==68);
    int id=0,proved=0,unknown=0,yes=0;
    std::ofstream f(argv[2]);assert(f);f<<"pid k policy mask result\n";
    for(auto& p:ps){
        assert(p.id=="mul12"&&p.n==42);
        for(auto& item:p.terms)for(auto x:item.m)assert(x&&x<4096);
        for(int rep=0;rep<6;++rep)for(int k=15;k<=18;++k){
            int idx[42];Term a[18],o[18];U mask=0;
            if(rep<3)windows37::select(p.terms.data(),42,k,idx,rnd()|1ULL);
            else {std::iota(idx,idx+42,0);std::shuffle(idx,idx+42,rnd);}
            for(int i=0;i<k;++i){
                assert(idx[i]>=0&&idx[i]<42);mask|=1ULL<<idx[i];a[i]=p.terms[idx[i]];
            }
            assert(std::popcount(mask)==k);
            int n=bound18(a,k);
            if(n!=PROVED)n=deep18(a,k,o);
            if(n==PROVED)++proved;
            else if(n==UNKNOWN)++unknown;
            else{
                ++yes;check(a,k,o,n);
                std::cout<<"NEW "<<id<<" "<<mask<<" "<<42-k+n<<std::endl;
            }
            f<<id<<" "<<k<<" "<<rep<<" "<<mask<<" "<<n;
            if(n>=0)for(int j=0;j<n;++j)for(auto x:o[j].m)f<<" "<<x;
            f<<"\n";
        }
        ++id;
    }
    assert(f.good());
    std::cout<<"checks="<<known<<" recovered="<<hit<<" false_exclusions=0 rows="<<id*24<<" proved="<<proved<<" unknown="<<unknown<<" shorter="<<yes<<std::endl;
}
