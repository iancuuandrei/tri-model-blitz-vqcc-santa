// SPDX-License-Identifier: Apache-2.0
// Search for a minimal protected quadratic set which grows to the full live
// space. Carries the terminal values as tags when computing the intersection.
#include "cuts.cc"
struct Label {
    Vec a[153]{},tag[153]{};
    bool insert(Vec x,Vec &v){
        for(int p;(p=x.lead())>=0;){
            if(a[p].lead()<0){a[p]=x;tag[p]=v;return true;}
            x=x^a[p];v=v^tag[p];
        }
        return false;
    }
};
static int closure(Vec *live,int size,Vec *basis,int n){
    Label forms;
    Space have;
    for(int i=0;i<n;i++)have.add(basis[i]);
    int start=0;
    while(start<n && n<size){
        for(int i=start;i<n;i++){
            Vec zero{};
            forms.insert(basis[i],zero);
            for(int j=1;j<i;j++)forms.insert(basis[i]&basis[j],zero);
        }
        start=n;
        Label row=forms;
        for(int j=9;j<size;j++){
            Vec x=live[j];
            if(!row.insert(x,x)){} // insert by value and carry the value through
            else continue;
            if(have.add(x))basis[n++]=x;
        }
    }
    return n;
}
extern "C" int bases(const Vec *initial,int q,const Vec *tail,int t,int protect,int tests,int seed,Vec *out,int *hist){
    std::mt19937_64 rng(seed);
    int best=0;
    for(int it=0;it<tests;it++){
        Vec live[96]{},use[96]{};
        Space S;
        int n=0;
        for(int j=0;j<9;j++){live[n]=use[n]=initial[j];S.add(live[n++]);}
        for(int j=0;j<protect;j++){
            Vec x{};
            for(int tries=0;tries<50;tries++){
                x={};u64 mask=rng();
                for(int l=0;l<q;l++)if(mask>>l&1)x=x^initial[9+l];
                if(S.add(x))break;
            }
            live[n]=use[n]=x;n++;
        }
        for(int j=t-1;j>=0&&n<86;j--)if(S.add(tail[j]))live[n++]=tail[j];
        int m=closure(live,n,use,9+protect);
        hist[m-9]++;
        if(m>best){
            best=m;
            std::copy(use+9,use+9+protect,out);
        }
        if(m==n)return it+1;
    }
    return 0;
}
