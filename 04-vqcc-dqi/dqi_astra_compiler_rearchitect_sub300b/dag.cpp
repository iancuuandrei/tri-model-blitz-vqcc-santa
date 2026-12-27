// SPDX-License-Identifier: Apache-2.0
#include "stream.h"
// Causal edges between ordered nodes, not a license to permute non-commuting
// operations. Stores last writers including conditional classical outcomes.
int main(int argc,char**argv){
 Data d(argv[1]);FILE*f=fopen("ends.txt","r");vector<int> stops;int v;
 while(fscanf(f,"%d",&v)==1)stops.push_back(v);fclose(f);assert(stops.back()==N);
 vector<int> last(Q+97542,-1),mark(stops.size(),-1),guard;int num=0;
 FILE*out=fopen("dependencies.csv","w");fprintf(out,"node,inputs,CX,HMR,CCX,CCZ,CSWAP,phaseZ_CZ,other\n");
 setvbuf(out,NULL,_IOFBF,131072);int i=0;
 for(int k=0;k<int(stops.size());k++){
    vector<int> p;int freq[128]={};
    auto use=[&](int c){if(c>=0&&c<k&&mark[c]!=k){mark[c]=k;p.push_back(c);}};
    int low=i;
    while(i<stops[k]){
       auto o=d.op(i++);int t=o.t&127;freq[t]++;
       if(o.c>=0)use(last[o.c+Q]);
       if(!guard.empty())use(guard.back());
       if(t==1){if(o.t==129)guard.push_back(k);else guard.pop_back();continue;}
       if(o.b>=0){use(last[Q+o.b]);last[Q+o.b]=k;}
       for(int a=0;a<o.k;a++)use(last[o.w[a]]);
       auto[x,y,z]=o.w;
       switch(t){
        case 17:case 18:case 80:last[x]=k;break;
        case 33:last[y]=k;break;case 34:last[x]=last[y]=k;break;
        case 49:last[z]=k;break;case 50:last[y]=last[z]=k;break;
       }
    }
    sort(p.begin(),p.end());fprintf(out,"%d,",k);
    for(int q:p){fprintf(out,"%d ",q);num++;}
    int b=freq[16]+freq[32];fprintf(out,",%d,%d,%d,%d,%d,%d,%d\n",freq[33],freq[80],freq[49],freq[48],freq[50],b,i-low-b-freq[33]-freq[80]-freq[49]-freq[48]-freq[50]);
 }
 d.done();assert(guard.empty());fclose(out);printf("edges %d\n",num);
}
