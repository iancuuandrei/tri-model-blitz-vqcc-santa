// SPDX-License-Identifier: Apache-2.0
#define LIBRARY_ONLY
#include "kernel.cpp"
#include <array>
#include <string>
using namespace std;
struct Spec{int a,f,h,g,l,mode,shift,dd,rm,dm;};
inline I quantize(I n,Spec s){
   I D=(n>>(s.a+1))*2+1;
   I z=(((D<<(s.a+1))-n)<<s.f);
   if(s.mode<9)z+=extra(n,s.a,s.f,s.mode);
   else{
       I d=n-(D<<s.a), mag=(d^(d>>31));
       I t=mag>>(s.a-3), m=(n>>19);
       int q=0;
       if (s.mode==9)q=(1+2*(t>=4)+4*(t>=6))>>(n>>21);
       if (s.mode==10)q=(1+2*(t>=4)+4*(t>=6))>>(m>=4);
       if (s.mode==11)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=4);
       if (s.mode==12)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=4); 
       if(s.mode==13)q=((t>=3)+2*(t>=5)+2*(t>=6)+2*(t>=7))>>(m>=4);
       if(s.mode==14)q=(n>>21)?(1+2*(t>=6)):(1+2*(t>=4)+4*(t>=6));
       if(s.mode==15)q=(n>>21)?(1+2*(t>=6)):(1+2*(t>=4)+2*(t>=6)+2*(t>=7));
       if(s.mode==16)q=(1+2*(t>=4)+4*(t>=6))>>(m>=3);
       if(s.mode==17)q=(1+2*(t>=4)+4*(t>=6))>>(m>=4); 
       if(s.mode>=18) {
          if(s.mode==18 || s.mode==19)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=4);
          if(s.mode==20)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=3);
          if(s.mode==21)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7)-(m==3)*(t>=6)*2)>>(m>=4);
          if(s.mode==22)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=3);
          if(s.mode==23)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7)-(m==3)*(t>=6)*2)>>(m>=4);
          if(s.mode==24)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=4);
          if(s.mode==25)q=(1+2*(t>=4)+2*(t>=6)+2*(t>=7))>>(m>=4);
          if(m>=6&&s.mode!=19&&s.mode!=22&&s.mode!=23&&s.mode!=24)q=0;
          if(m==7&&s.mode!=24)q=0;
          if(s.mode==24&&m==7&&(n>>18&1))q=0;
          if(s.mode==25&&m>=4)q=0;
       }
       z+=scale(q,s.f-5+(s.a-9)*2);
   }
   z+=s.shift;
   I rr=0,q=root(z,s.f,s.h,s.rm,&rr);
   int w=22+s.f-s.h;
   I low=(rr&((1LL<<w)-1))>>(w-s.g);
   if(s.dd==-1)low=s.g?1<<(s.g-1):0;else low^=s.dd;
   return bm(q,D,s.a,s.h,s.g,s.l,s.dm,low)<<(25-s.l);
}
void trial(Spec s,bool screen,const char* path=nullptr){
    int step=screen?71:1;
    double lo=1e9,hi=-1e9,w=0;int bad=0,at=0;
    vector<I> words(MAX_X*(path?1:0));
    
    for(I x=1;x<=MAX_X;x+=step){
        int k=::norm(x); I n=x<<(2*k);
        I y=quantize(n,s);
        if(path)words[x-1]=(y<<k)&((1LL<<36)-1);
        double e=(double(y)*sqrt(double(n))/(1LL<<36)-1.0)*(1<<24);
        if(abs(e)>w){w=abs(e);at=x;}
        lo=min(lo,e);hi=max(hi,e);bad+=abs(e)>1;
    }
    printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.8f,%.8f,%d,%d\n",s.a,s.f,s.h,s.g,s.l,s.mode,s.shift,s.dd,s.rm,s.dm,lo,hi,bad,at);
    if(path){FILE* file=fopen(path,"wb");if(!file)abort();fwrite(words.data(),8,MAX_X,file);fclose(file);}
}
int main(int argc,char** argv){setvbuf(stdout,nullptr,_IOLBF,1024);
    if(argc==12){trial({atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]),atoi(argv[7]),atoi(argv[8]),atoi(argv[9]),atoi(argv[10])},false,argv[11]);return 0;}
    printf("a,f,h,g,l,mode,shift,dd,rm,dm,lo,hi,bad,at\n");
    for(int f:{5,6,7})for(int a:{9,8,10})for(int h:{24,25,26})for(int H:{26,27,28,29})if(H>=h && H<=22+f)
    for(int l:{24,25})for(int mode:{0,1,3,5,8,9,11,13,14,15,16}){
        if(a==8 && mode>1)continue;
        if(a==10 && mode!=1 &&mode!=8)continue;
        for(int dd:{0,-1})trial({a,f,h,H-h,l,mode,0,dd,0,0},true);
    }
    return 0;
}

