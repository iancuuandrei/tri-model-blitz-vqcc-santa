// Exact minimization over binary decision trees querying any one
// address digit at a node. Leaves choose one feasible output mask.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cstdlib>
constexpr int n=14;
struct Node {unsigned mask; uint16_t leaves; uint8_t depth; uint8_t split;};
struct Trees {
    int t[n+1];
    std::vector<Node> dp;
    int pos=0;
    Trees(){
        t[0]=1;
        for(int i=1;i<=n;++i)t[i]=3*t[i-1];
        dp.resize(t[n]);
    }
    void optimize(unsigned*in){
        for(int i=0;i<t[n];i++){
            int u=i,ix=0,first=-1;
            unsigned free=0;
            for(int j=0;j<n;j++,u/=3){
                int s=u%3;
                if(s==2){
                    free|=1u<<j;
                    first=j;
                }
                else ix|=s<<j;
            }
            auto &a=dp[i];
            a.mask=first<0?in[ix]:dp[i-t[first]].mask & dp[i-2*t[first]].mask;
            if(a.mask){a.leaves=1;a.depth=0;a.split=255;continue;}
            int cost=1<<28;
            while(free){
                int j=__builtin_ctz(free);free&=free-1;
                auto &r=dp[i-t[j]],&l=dp[i-2*t[j]];
                int s=l.leaves+r.leaves;
                int d=1+std::max(l.depth,r.depth);
                if(32*s+d<cost){
                    cost=32*s+d;
                    a.leaves=s;a.depth=d;a.split=j;
                }
            }
        }
    }
    void emit(int i,int *tree){
        auto &a=dp[i];
        if(a.mask){
            tree[pos++]=-1;
            tree[pos++]=int(a.mask);
        }else{
            int j=a.split;
            tree[pos++]=j;
            emit(i-2*t[j],tree);
            emit(i-t[j],tree);
        }
    }
};
extern "C" __declspec(dllexport) int solve14(unsigned *in,int *out) {
    Trees tree;
    tree.optimize(in);
    tree.emit(tree.t[n]-1,out);
    return tree.pos;
}
