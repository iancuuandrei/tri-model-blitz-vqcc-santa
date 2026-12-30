// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cassert>
#include <algorithm>
#include <bit>
#include <vector>
#include <array>
#include <cstdint>
using U=unsigned long long;using I=unsigned;
using namespace std;
// Matrix represented by eight byte columns.
inline int rank8(U v,int stop=8){
    unsigned char b[8]{};int n=0;
    for(;v;v>>=8){
        I x=v&255;
        while(x){
            auto& w=b[countr_zero(x)];
            if(!w){w=x;if(++n>stop)return n;break;}x^=w;
        }
    }
    return n;
}
U transp(U m){
    U r=0;
    for(;m;m&=m-1){int i=countr_zero(m);r|=1ULL<<((i%8)*8+i/8);}
    return r;
}
int span8(U v,I* out){
    int n=1;out[0]=0;
    for(;v;v>>=8){
        I x=v&255;
        if(find(out,out+n,x)!=out+n)continue;
        for(int j=0;j<n;++j)out[j+n]=out[j]^x;
        n*=2;
    }
    return n;
}
U act(U m,I x){
    U a=0;
    for(;x;x&=x-1)a^=m>>(8*countr_zero(x));
    return a&255;
}
U prod(U a,U b){
    U c=0;
    for(int i=0;i<8;++i)c|=act(a,(b>>(8*i))&255)<<(8*i);
    return c;
}
U outer(I a,I b){
    U x=0;
    for(;b;b&=b-1)x|=U(a)<<(8*countr_zero(b));
    return x;
}
struct E { U e;I z[16]; };
vector<E> ep[5];
void init(){
    for(int x=0;x<65536;++x){
        U v=0;for(int j=0;j<4;++j)v|=U((x>>(j*4))&15)<<(j*8);
        if(prod(v,v)!=v)continue;
        E e;e.e=v;
        for(int i=0;i<16;++i)e.z[i]=act(v,i);
        ep[rank8(v)].push_back(e);
    }
    assert(ep[0].size()==1&&ep[1].size()==120&&ep[2].size()==560&&ep[3].size()==120&&ep[4].size()==1);
}
vector<U> sub(U mat,int k){
    I q[256],p[8];assert(span8(mat,q)==16);
    for(int i=0;i<8;++i)p[i]=find(q,q+16,(mat>>(8*i))&255)-q;
    vector<U> out;
    for(auto& e:ep[k]){
        U u=0;
        for(int i=0;i<8;++i)u|=U(q[e.z[p[i]]])<<(8*i);
        assert(rank8(u)==k && rank8(u^mat)==4-k);
        out.push_back(u);
    }
    return out;
}
struct Option{int id[3];U residual;};
struct TrySet{
    vector<U> parts[3];
    int k[3];
    vector<Option> sol;
    U tests=0,passed=0;
    void search(U a,const U* mat,const int* counts){
        int order[3]={0,1,2};
        for(int i=0;i<3;++i){
            k[i]=counts[i];parts[i]=sub(mat[i],k[i]);
        }
        sort(order,order+3,[&](int i,int j){return parts[i].size()<parts[j].size();});
        int u=order[0],v=order[1],w=order[2];Option t;
        // rank of base before the final choice is at most 3 plus
        // min(k,4-k), since one can instead absorb the complement.
        for(int i=0;i<(int)parts[u].size();++i)for(int j=0;j<(int)parts[v].size();++j){
            U b=a^parts[u][i]^parts[v][j];++tests;
            int lim=3+min(k[w],4-k[w]);
            if(rank8(b^(k[w]>2?mat[w]:0ULL),lim)>lim)continue;
            ++passed;
            t.id[u]=i;t.id[v]=j;
            for(int l=0;l<(int)parts[w].size();++l){
                U f=b^parts[w][l];if(rank8(f,3)>3)continue;
                t.id[w]=l;t.residual=f;sol.push_back(t);
            }
        }
    }
};
bool compatible(int a,int i,int b,int j,int h){
    U x=ep[a][i].e,y=ep[b][j].e,z=prod(x,y);
    return z==prod(y,x)&&rank8(z)==h;
}
bool shared(U a,U b,U& q){
    if(rank8(a)<3&&rank8(b)<3){q=0;return true;}
    if(rank8(a)!=3)swap(a,b);
    I x[256],y[256];assert(span8(a,x)==8&&span8(transp(a),y)==8);
    for(int i=1;i<8;++i)for(int j=1;j<8;++j){
        U m=outer(x[i],y[j]);
        if(rank8(a^m)<=2&&rank8(b^m)<=2){q=m;return true;}
    }
    return false;
}
int main(int argc,char**argv){
    assert(argc==4);
    init();
    FILE* f=fopen(argv[1],"r");FILE* out=fopen(argv[2],"w");FILE* win=fopen(argv[3],"w");
    assert(f&&out&&win);
    int id,orbit,t,x,y,a[3],b[3],h[3],total=0,found=0;
    U X,Y,mat[3];
    while(fscanf(f,"%d%d%d%d%d%llu%llu",&id,&orbit,&t,&x,&y,&X,&Y)==7){
        for(auto& v:mat)assert(fscanf(f,"%llu",&v)==1);
        for(auto g:{a,b,h})for(int i=0;i<3;++i)assert(fscanf(f,"%d",g+i)==1);
        TrySet A,B;A.search(X,mat,a);B.search(Y,mat,b);
        U simultaneous=0,join=0,good=0;
        for(auto& s:A.sol)for(auto& u:B.sol){
            bool ok=true;
            for(int j=0;j<3&&ok;++j)ok=compatible(a[j],s.id[j],b[j],u.id[j],h[j]);
            if(!ok)continue;
            ++simultaneous;
            if(rank8(s.residual^u.residual,4)>4)continue;
            ++join;
            U q=0;
            if(!shared(s.residual,u.residual,q))continue;
            if(!good){
                fprintf(win,"%d %d %d %d %d",id,orbit,t,x,y);
                for(int j=0;j<3;++j)fprintf(win," %llu %llu %llu %llu %llu",mat[j],A.parts[j][s.id[j]],B.parts[j][u.id[j]],ep[a[j]][s.id[j]].e,ep[b[j]][u.id[j]].e);
                fprintf(win," %llu %llu %llu\n",s.residual,u.residual,q);fflush(win);
            }
            ++good;
        }
        fprintf(out,"%d %d %llu %llu %llu %llu %zu %zu %llu %llu %llu\n",id,orbit,A.tests,B.tests,A.passed,B.passed,A.sol.size(),B.sol.size(),simultaneous,join,good);fflush(out);
        ++total;found+=good!=0;
    }
    assert(total==120);printf("checked=%d successful_frames=%d\n",total,found);
    fclose(out);fclose(win);fclose(f);
}
