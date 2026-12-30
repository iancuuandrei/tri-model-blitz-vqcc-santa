// SPDX-License-Identifier: Apache-2.0
// Discover sufficient reversible codes before assigning any cost to the encoder.
#define main disabled_native_screen
#include "sweep.cpp"
#undef main
#include <map>
#include <set>
#include <tuple>
struct Row{int x,n,k,d,q,y;};
constexpr int H=27;
int rem(const Row& u,int j){
   int top=u.y>>(25-j);
   return (I(u.q)-(I(2*top+1)*(2*u.d+1)<<(14-j))) & ((1<<(28-j))-1);
}
int main(){
    vector<Row> legal;
    vector<int> first(1<<22);
    FILE* out=fopen("cuts.csv","w");
    fprintf(out,"stage,prefix,width,extra,conflicts,first_x1,first_x2,keys,ambient_wires\n");
    for(int x=1;x<=MAX_X;x++){
        int k=::norm(x),n=x<<(2*k);
        if(first[n])continue;
        first[n]=x;
        int d=n>>10,D=2*d+1;
        int a=(n>>9&1)^1;
        I t=n-(D<<9),v=(t^(t>>31))>>6;
        int step=(1+2*(v>=4)+2*(v>=6)+2*(v>=7))>>(n>>21);
        if(n>>20==3)step=0;
        I Z=(I(1024*D-n)<<6)+2*step-1,rr;
        I q=root(Z,6,26,0,&rr);
        I field=2*q+((rr>>1)&1);
        I y=bm(q,D,9,26,1,25,0,(rr>>1)&1);
        if(y!=quantize(n,{9,6,26,1,25,18,-1,0,0,0}) || (Z<0))abort();
        legal.push_back({x,n,k,d,(int)field,(int)y});
    }
    sort(legal.begin(),legal.end(),[](auto a,auto b){return a.d<b.d;});
    fprintf(stderr,"Normalized rows %zu\n",legal.size());
    // Information retained after the root: use the q prefix and a D suffix.
    for(int extra=0;extra<=5;extra++){
        for(int p=0;p<=18;p++){
            vector<int> seen(1<<(p+extra),-1);
            int bad=0,i1=0,i2=0,nkeys=0;
            for(int i=0;i<(int)legal.size();i++){
                auto u=legal[i];
                int key=((u.q>>(H-p))&((1<<p)-1))|((u.d&((1<<extra)-1))<<p);
                int& z=seen[key];
                if(z==-1){z=i;nkeys++;continue;}
                if(legal[z].d!=u.d){if(!bad){i1=legal[z].x;i2=u.x;}bad++;}
            }
            fprintf(out,"root,%d,27,%d,%d,%d,%d,%d,%d\n",p,extra,bad,i1,i2,nkeys,31+extra);
            if(!bad)break;
        }
    }
    fflush(out);
    for(int j=6;j<=14;j++){
        int width=28-j;
        for(int p=0;p<=width;p++){
            int bad=0,i1=0,i2=0,nkeys=0;
            vector<int> stamp(1<<p,-1);
            for(int i=0;i<(int)legal.size();i++){
                auto u=legal[i];
                int key=rem(u,j)>>(width-p);
                int& z=stamp[key];
                if(z==-1||legal[z].d!=u.d){z=i;nkeys++;continue;}
                if((legal[z].y^u.y)>>(25-j)){if(!bad){i1=legal[z].x;i2=u.x;}bad++;}
            }
            fprintf(out,"handover,%d,%d,%d,%d,%d,%d,%d,%d\n",j,width,p,bad,i1,i2,nkeys,16+width);
            if(!bad)break;
        }
        // D and final low digits of the quotient, with and without the three
        // leftover nonsign wires.
        for(int p=0;p<=25-j;p++){
            int bad=0,i1=0,i2=0,nkeys=0;
            vector<int> stamp(1<<p,-1);
            for(int i=0;i<(int)legal.size();i++){
                auto u=legal[i];
                int key=(u.y>>(25-j-p))&((1<<p)-1);
                int& z=stamp[key];
                if(z==-1||legal[z].d!=u.d){z=i;nkeys++;continue;}
                if((legal[z].y^u.y)>>(25-j)){if(!bad){i1=legal[z].x;i2=u.x;}bad++;}
            }
            fprintf(out,"endpoint,%d,%d,%d,%d,%d,%d,%d,%d\n",j,width,p,bad,i1,i2,nkeys,16+width);
            if(!bad)break;
        }
        fflush(out);
    }
    // Endpoint replaces the high bits of the divisor with the already
    // determined high quotient. Remaining divisor bits must decode the rest.
    for(int keep=0;keep<=5;keep++){
        for(int p=8;p<=20;p++){
            vector<int> stamp(1<<(p+keep),-1);
            int bad=0,i1=0,i2=0,nkeys=0;
            for(int i=0;i<(int)legal.size();i++){
                auto u=legal[i];
                int key=((u.y>>(25-p))&((1<<p)-1))|((u.d&((1<<keep)-1))<<p);
                int& z=stamp[key];
                if(z==-1){z=i;nkeys++;continue;}
                if(legal[z].d!=u.d){if(!bad){i1=legal[z].x;i2=u.x;}bad++;}
            }
            fprintf(out,"decode,%d,25,%d,%d,%d,%d,%d,%d\n",p,keep,bad,i1,i2,nkeys,32+keep);
            if(!bad)break;
        }
    }
    fclose(out);
}

