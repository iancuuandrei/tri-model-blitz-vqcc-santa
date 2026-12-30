#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
using I=long long;
constexpr int L=31;
I holes[22][2],weight[9][128], bits[9][128][128], part[10][512][128], cost[10][L+1];
int state[10][128],p[9],bestp[9],bestflip;
I best,visits;
void visit(int b,int budget){
  visits++;
  // For a fixed mask tuple all polarity vectors annihilate the same
  // angular terms. At most 44 of 512 polarities hit missing addresses.
  const int count=1<<(9-b);
  bool invalid[512]={};
  for(auto &hole:holes){
    int f=state[b][hole[0]]^(int(hole[1])>>b);
    invalid[f]=invalid[(count-1)^f]=true;
  }
  I value=std::numeric_limits<I>::min();
  int flip=-1;
  for(int f=0;f<count;f++){
    if(invalid[f])continue;
    I bound=cost[b][budget];
    for(int q=0;q<128;q++)bound+=part[b][state[b][q]^f][q];
    if(bound>=best)return;
    if(bound>value){value=bound;flip=f;}
  }
  if(!b){
    if(flip<0)std::abort();
    best=value;bestflip=flip;std::copy(p,p+9,bestp);return;
  }
  for(int i=budget;i>=0;i--){
    p[b-1]=i;
    for(int q=0;q<128;q++)state[b-1][q]=2*state[b][q]+int(bits[b-1][i][q]!=0);
    visit(b-1,budget-i);
  }
}
int main(int argc,char**argv){
  if(argc!=2)return 2;
  std::ifstream in(argv[1],std::ios::binary);
  if(!in)return 2;
  in.read((char*)holes,sizeof(holes));
  in.read((char*)weight,sizeof(weight));in.read((char*)bits,sizeof(bits));
  for(int b=0;b<=9;b++)in.read((char*)part[b],(1<<(9-b))*128*sizeof(I));
  if(!in)return 2;
  for(int b=1;b<=9;b++)for(int l=0;l<=L;l++){
    cost[b][l]=std::numeric_limits<I>::max();
    for(int t=0;t<=l;t++)cost[b][l]=std::min(cost[b][l],cost[b-1][l-t]+weight[b-1][t]);
  }
  std::puts("support,min_witness_sum,margin_upper,visited,polarity,p0,p1,p2,p3,p4,p5,p6,p7,p8");
  best=std::numeric_limits<I>::max();
  for(int s=0;s<=L;s++){
    visits=0;visit(9,s);
    std::printf("%d,%lld,%lld,%lld,%d",s,best,(-best)/256,visits,bestflip);
    for(int t:bestp)std::printf(",%d",t);
    std::puts("");std::fflush(stdout);
  }
}
