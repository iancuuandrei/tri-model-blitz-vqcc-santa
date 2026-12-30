// SPDX-License-Identifier: Apache-2.0
// Exact line-incidence maximum in a 24-bit quotient. No randomization or truncated enumeration.
#include <bit>
#include <cstdint>
#include <vector>
#include <set>
#include <map>
#include <algorithm>
#include <utility>
using V=uint64_t;
struct Plane{int y,z;};
extern "C" __declspec(dllexport) int scan(const uint32_t* cols,V* output){
 std::vector<Plane> planes;
 for(int y=1;y<32;y++)for(int z=y+1;z<32;z++)if((y^z)>z)planes.push_back({y,z});
 auto f=[&](int i,int j){return V(cols[23*i+j]);};
 auto paircol=[&](int y,int z,int j){return f(y,j)^(f(z,j)<<24);};
 std::map<V,std::set<V>> lines;
 int maxk=0,systems=0;V solutions=0;
 for(int i=0;i<155;i++)for(int j=i;j<155;j++){
   auto [a,b]=planes[i];auto [c,d]=planes[j];int rs[]={c,d,c^d};
   for(int y:rs)for(int z:rs)if(y!=z){
     if(i==j&&y==a&&z==b)continue; // injectivity established separately
     ++systems;
     V piv[48]{},tags[48]{},kernel[46]{};int k=0;
     for(int q=0;q<46;q++){
       V v=q<23?paircol(a,b,q):paircol(y,z,q-23),t=V(1)<<q;
       while(v){
         int h=std::countr_zero(v);
         if(!piv[h]){piv[h]=v;tags[h]=t;break;}
         v^=piv[h];t^=tags[h];
       }
       if(!v)kernel[k++]=t;
     }
     maxk=std::max(k,maxk);V x=0;
     for(V mask=1;mask<(V(1)<<k);mask++){
       ++solutions;x^=kernel[std::countr_zero(mask)];
       V u=x&((V(1)<<23)-1),v=x>>23;
       V aa=(V(i)<<23)|u,bb=(V(j)<<23)|v;if(aa==bb)continue;
       V p=0,q=0;
       while(u){int r=std::countr_zero(u);p^=f(a,r);q^=f(b,r);u&=u-1;}
       if(!p||!q||p==q)continue;
       V lo=std::min({p,q,p^q}),hi=std::max({p,q,p^q});
       auto& coll=lines[lo|(hi<<24)];coll.insert(aa);coll.insert(bb);
     }
   }
 }
 int best=1;for(auto& it:lines)best=std::max(best,(int)it.second.size());
 output[0]=systems;output[1]=maxk;output[2]=solutions;output[3]=lines.size();output[4]=best;
 return best;
}
