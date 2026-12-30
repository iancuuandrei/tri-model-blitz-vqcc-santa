// SPDX-License-Identifier: Apache-2.0
// Check wider certificates from the original terms. No Python matrix or FWHT implementation reused.
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <algorithm>
#include <bit>
using B=unsigned;
struct T{B v[3];};
struct Set{
    T t[18];int k=0;
    void peel(){
        while(k){
            int pos=-1;
            for(int i=0;i<k&&pos<0;++i){
                int f=0;
                for(int q=0;q<3;++q){
                    B basis[12]{};
                    for(int j=0;j<k;++j)if(i!=j){
                        B a=t[j].v[q];
                        while(a){B& p=basis[std::countr_zero(a)];if(!p){p=a;break;}a^=p;}
                    }
                    B a=t[i].v[q];while(a&&basis[std::countr_zero(a)])a^=basis[std::countr_zero(a)];
                    f+=bool(a);
                }
                if(f>=2)pos=i;
            }
            if(pos<0)return;
            t[pos]=t[--k];
        }
    }
};
static int checks=0;
void transform(int* v,int n){
    for(int s=n>>1;s;s>>=1)for(int j=0;j<n;++j)if(!(j&s)){
        int a=v[j],b=v[j+s];v[j]=a+b;v[j+s]=a-b;
    }
}
struct Projection{int z; B vec;};
struct Frame{
    int rank[4096]{},n=1;
    Projection cuts[40]{};int nc=0;
    void add(int z,B v){
        if(!v)return;
        for(int i=0;i<nc;++i)if(cuts[i].z==z&&cuts[i].vec==v)return;
        if(nc<40)cuts[nc++]={z,v};
    }
    void fill(const Set& a,int z){
        int x=(z+1)%3,y=(z+2)%3;
        B words[4096]{},base[18]{};n=1;nc=0;
        for(int j=0;j<12;++j){
            B v=0;for(int u=0;u<a.k;++u)v|=((a.t[u].v[z]>>j)&1)<<u;
            while(v){
                B& b=base[std::countr_zero(v)];
                if(!b){b=v;for(int i=0;i<n;++i)words[n+i]=words[i]^v;n*=2;break;}
                v^=b;
            }
        }
        for(int j=1;j<n;++j){
            B m[12]{};
            for(B w=words[j];w;w&=w-1){
                auto& s=a.t[std::countr_zero(w)];
                for(B u=s.v[x];u;u&=u-1)m[std::countr_zero(u)]^=s.v[y];
            }
            int r=0; B p[12]{},cx=0,cy=0;
            for(int i=0;i<12;++i)if(m[i]){
                B u=m[i];cx|=1u<<i;cy=u;
                while(u){
                    B& v=p[std::countr_zero(u)];
                    if(!v){v=u;r++;break;}u^=v;
                }
            }
            if(r==1){add(x,cx);add(y,cy);}
            rank[j]=r;
        }
    }
    // Return 1 by the single-character bounds, 2 by additional pair bounds.
    int deny(int r,bool pairs){
        if(n<=1)return 0;
        int mean[4096],sign[4096],need[4096],cap[4096],active[4096],q[4096];
        for(int j=0;j<n;++j){mean[j]=rank[j];sign[j]=1-2*(rank[j]&1);}
        transform(mean,n);transform(sign,n);int H=n/2,route=1;
        for(int p=0;p<n;++p){
            int s=r*H-mean[0]-H+sign[p]/2;
            if(s<0||s%2)continue;
            int lo=0,hi=0,c=0;bool valid=true;
            for(int i=1;i<n;++i){
                q[i]=mean[i]-sign[i^p]/2;
                int a=0,b=r;
                while(a<=r&&a*H+q[i]<-s)++a;
                while(b>=0&&b*H+q[i]>s)--b;
                if(a>b){valid=false;break;}
                need[i]=a;cap[i]=b;lo+=a;hi+=b;
                if(b)active[c++]=i;
            }
            if(!valid||lo>r||hi<r)continue;
            if(!pairs||c>220)return 0;
            route=2;
            bool changed=true;
            while(changed&&valid){
                changed=false;
                for(int i=0;i<c;++i){
                    int u=active[i];if(!cap[u])continue;
                    int sum=cap[u];
                    for(int j=0;j<c&&sum<r;++j){
                        int v=active[j];if(i==j||!cap[v])continue;
                        if(2*H+q[u]+q[v]+q[u^v]<=s)sum+=cap[v];
                    }
                    if(sum<r){
                        if(need[u]){valid=false;break;}
                        cap[u]=0;changed=true;
                    }
                }
            }
            if(valid)return 0;
        }
        return route;
    }
};
static int limit=0;
static Projection path[20]{};
int search(const Set& a,int r,int depth,int stop){
    if(++checks>limit)return 0;
    Frame m[3];
    for(int z=0;z<3;++z){
        m[z].fill(a,z);
        int way=m[z].deny(r,true);
        if(way){
            std::printf(" %d %d %d",depth,z,way);
            for(int j=0;j<depth;++j)std::printf(" %d %u",path[j].z,path[j].vec);
            return 1;
        }
    }
    if(depth==stop||!r)return 0;
    for(int z=0;z<3;++z)for(int j=0;j<m[z].nc;++j){
        auto e=m[z].cuts[j];Set child;
        for(int i=0;i<a.k;++i){
            T t=a.t[i];B& v=t.v[e.z];
            if(v&(e.vec&-e.vec))v^=e.vec;
            if(v)child.t[child.k++]=t;
        }
        if(child.k<r)continue;
        path[depth]=e;
        if(search(child,r-1,depth+1,stop))return 1;
        if(checks>limit)return 0;
    }
    return 0;
}
int main(int argc,char**argv){
    assert(argc==2);FILE* f=std::fopen(argv[1],"r");assert(f);
    int id,k,mode;
    while(std::fscanf(f,"%d%d%d",&id,&k,&mode)==3){
        Set a;a.k=k;assert(k<=18);
        for(int i=0;i<k;++i)for(auto& x:a.t[i].v){int ok=std::fscanf(f,"%u",&x);assert(ok==1&&x&&x<4096);}
        a.peel();std::printf("%d %d",id,a.k);
        if(mode>=0){
            Frame m;m.fill(a,mode);assert(m.deny(a.k-1,false)==1);
            std::printf(" 0 %d 1",mode);
        }else{
            checks=0;limit=240;
            if(!search(a,a.k-1,0,4))std::printf(" -1 -1 0");
        }
        std::puts("");std::fflush(stdout);
    }
    std::fclose(f);
}
