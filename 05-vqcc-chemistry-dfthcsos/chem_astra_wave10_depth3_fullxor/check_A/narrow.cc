// SPDX-License-Identifier: Apache-2.0
#include "subalgebra.cc"
#include "residue.inc"
// Forcing a codimension-d subspace of the 32-label algebra. The last d
// equations are quadratic, so evaluate them only on affine solutions.
extern "C" int extendNarrow(Vec*H,Vec*Z,int nZ,Vec*O,int nO,int dim,unsigned*ell,
                            Vec*out,u64 seed,int limit,int*counts) {
    std::mt19937_64 rng(seed);
    Elt core,full,thin;
    for(int i=0;i<dim;i++){core.add(H[i]);full.add(H[i]);thin.add(H[i]);}
    for(int i=0;i<32;i++)full.add(lo(1ull<<i));
    for(int j=0;j<nZ;j++){full.add(Z[j]);thin.add(Z[j]);}
    Residue compact(full);
    for(int step=0;step<std::min(16,nZ);step++){
        int attempt=0;
        bool found=false;
        for(;attempt<limit;attempt++){
            int n=nO+step;
            u64 mask=(1ull<<n)-1;
            u64 p=rng()&mask,q=rng()&mask;
            if(attempt%3==0)p=1ull<<(rng()%2);
            if(!p||!q||p==q)continue;
            Vec a=mult(p,O),b=mult(q,O);
            u64 ker[64];int nk=0;u64 z=0;
            if(compact.ok){
                if(!compact.solve(a,b,ker,nk,z))continue;
            }else{
                Elt R=full;
                for(int j=0;j<32;j++){
                    Vec h=lo(1ull<<j);
                    u64 v=1ull<<j;
                    if(!R.push(h&b,v))ker[nk++]=v;
                    v=1ull<<(32+j);
                    if(!R.push(h&a,v))ker[nk++]=v;
                }
                if(R.push(a&b,z))continue;
            }
            // Adjust representatives by elements of the nullspace so that
            // both factors already live in the compressed algebra.
            bool ok=true;
            for(int h=0;ell[h]&&ok;h++)for(int j=0;j<2;j++){
                u64 m=u64(ell[h])<<(32*j);
                int ix=0;while(ix<nk&&!__builtin_parityll(m&ker[ix]))ix++;
                if(ix==nk){
                    if(__builtin_parityll(m&z)){ok=false;break;}
                    continue;
                }
                u64 v=ker[ix];ker[ix]=ker[--nk];
                if(__builtin_parityll(m&z))z^=v;
                for(int r=0;r<nk;r++)if(__builtin_parityll(m&ker[r]))ker[r]^=v;
            }
            if(!ok)continue;
            u64 m=rng();for(int i=0;i<nk;i++)if(m>>i&1)z^=ker[i];
            int mx=1<<std::min(nk,6);
            for(int j=0;j<mx;j++){
                if(j)z^=ker[__builtin_ctz(j)];
                Vec u=a^lo(z&0xffffffffull),v=b^lo(z>>32),prod=u&v;
                if(!thin.contains(prod)||core.contains(prod))continue;
                assert(core.contains(u)&&core.contains(v));
                out[2*step]=u;out[2*step+1]=v;O[n]=prod;
                core.add(prod);
                found=true;break;
            }
            if(found)break;
        }
        counts[step]=attempt;
        if(!found)return step;
    }
    return std::min(nZ,16);
}
