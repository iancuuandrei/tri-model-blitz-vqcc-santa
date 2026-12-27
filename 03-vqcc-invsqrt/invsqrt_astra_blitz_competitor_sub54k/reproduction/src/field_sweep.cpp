// SPDX-License-Identifier: Apache-2.0
#define main screen_only
#include "field.cpp"
#undef main
int main(int argc,char**argv){
    int f=argc>1?atoi(argv[1]):5;
    int a0=argc>2?atoi(argv[2]):0;
    int b0=argc>3?atoi(argv[3]):0;
    // Bin the admissible N corrections at every 2^7 stride.
    array<int,4096> L,H,LL,HH;
    L.fill(-10000);H.fill(10000); LL=L;HH=H;
    int low;
    for(int x=1;x<=MAXX;x++){
        int n=x;while(n<(1<<20))n*=4;
        int d=2*(int)sqrt(n>>6)+1;
        int a=divi(n-16*d*d,d,5,f,a0,0,low);
        int p=divi(~a,d,8,1,b0,0,low);
        int r=(p>>7)+2048;
        double nominal=68719476736./sqrt(n);
        double tol=nominal/(1<<24);
        double goal=nominal*(d/128.)-(1<<27)-p*2;
        int lo=ceil(goal-8.0001),hi=floor(goal+8.0001);
        auto mapY=[&](int c){return mainword(d,p*2+c,low);};
        // Choose a fixed uniform phase scale for this diagnostic. Never use as a proof.
        for(int mode=0;mode<2;mode++){
            double shift=mode?0.35:0.0;
            double lb=nominal-tol-shift,ub=nominal+tol-shift;
            for(int j=0;j<20&&mapY(lo)<lb;j++)lo++;
            for(int j=0;j<20&&mapY(lo-1)>=lb;j++)lo--;
            for(int j=0;j<20&&mapY(hi)>ub;j++)hi--;
            for(int j=0;j<20&&mapY(hi+1)<=ub;j++)hi++;
            auto &l=mode?LL:L,&h=mode?HH:H;
            l[r]=max(l[r],max(lo,-524288-p*2));h[r]=min(h[r],min(hi,524287-p*2));
        }
    }
    for(int which:{0,1}){
        auto &l=which?LL:L,&h=which?HH:H;
        int m=0,z=0;
        for(int i=0;i<4096;i++){
            int lm=l[i]+((l[i]^i)&1);
            if(lm>h[i])m++;
            if(l[i]>h[i])z++;
        }
        printf("shift %d: impossible rows %d with parity %d\n",which,z,m);
        for(int cb:{0,6,5,4}){
            int best=5000,of=0;
            for(int bias=-12;bias<=24;bias++){
                int bad=0;
                for(int i=0;i<4096;i++){
                    int t=i-2048;
                    double a=(t+.5)/262144., b=cb?((t>>(12-cb))+.5)/(1<<(6+cb)):a;
                    double y=(1<<27)*(3./8*a*a+5./16*b*b*b+35./128*b*b*b*b);
                    int c=2*lround((y+bias*0.25-(t&1))/2)+(t&1);
                    bad+=c<l[i]||c>h[i];
                }
                if(bad<best){best=bad;of=bias;}
            }
            printf("cube %d bad %d offset %.2f\n",cb,best,of*.25);
        }
    }
    FILE*fp=fopen(argv[4],"wb");
    for(auto *r:{&L,&H,&LL,&HH})fwrite(r->data(),4,4096,fp);
    fclose(fp);
}
