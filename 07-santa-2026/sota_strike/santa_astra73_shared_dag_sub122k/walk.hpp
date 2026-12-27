// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "closure.hpp"
// Mutable hash of one-operation neighborhoods. A substitution changes only
// the incident row and column. Each bucket supports lookup in both directions.
struct Dynamic {
    struct Node {U v;Edge e;int next,prev;};
    vector<Node> nodes;
    vector<int> head;
    int mask;
    void pairAt(const Dag& d,int i,int j,bool erase){
        if(i<j)swap(i,j);
        int start=(i*(i+1)/2+j)*4;
        if(erase){
            for(int t=start;t<start+4;t++){
                auto& w=nodes[t];if(!w.v)break;
                if(w.prev>=0)nodes[w.prev].next=w.next;
                else head[mix(w.v)&mask]=w.next;
                if(w.next>=0)nodes[w.next].prev=w.prev;
                w.v=0;
            }
        }else{
            pairs(i,j,d.v[i],d.v[j],d.lim,[&](U x,Edge e){
                int& k=head[mix(x)&mask];
                nodes[start]={x,e,k,-1};
                if(k!=-1)nodes[k].prev=start;
                k=start++;
            });
        }
    }
    void reset(const Dag& d){
        int n=d.n;int m=bit_ceil(unsigned(4*n*n+64));
        mask=m-1;head.assign(m,-1);nodes.assign(2*n*(n+1),Node{});
        for(int i=0;i<n;++i)for(int j=0;j<=i;++j)pairAt(d,i,j,false);
    }
    void change(const Dag& d,int i){for(int j=0;j<d.n;j++){pairAt(d,i,j,true);pairAt(d,i,j,false);}}
    template<class F> void each(U x,F&& f)const{
        for(int t=head[mix(x)&mask];t!=-1;t=nodes[t].next)
            if(nodes[t].v==x)f(nodes[t].e);
    }
};
struct Walk{
    Search& s;Dag& g;Rng& rng;
    Dynamic pool;int location[2048];
    int h;
    int stamp[N]{};
    int step=0;
    U previous[N]{};
    int rejected=0;U lastRejected=0;
    Walk(Search& q):s(q),g(q.g),rng(q.rng){}
    int index(U x)const{
        int k=mix(x)&2047;
        while(location[k]>=0&&g.v[location[k]]!=x)k=(k+1)&2047;
        return k;
    }
    void update(){
        fill_n(location,2048,-1);
        s.arcs.clear(h);
        for(int i=0;i<h;i++){location[index(g.v[i])]=i;s.children[i].clear();}
        for(int i=g.m;i<h;i++){
            Edge e=g.e[i];s.children[e.a].push_back(i);if(e.a!=e.b)s.children[e.b].push_back(i);
            pool.each(g.v[i],[&](Edge f){s.arcs.add(i,f);});
        }
        s.proof=g.e;
    }
    void reset(const Dag& d){
        s.init(d,false);h=g.n;pool.reset(g);update();
        fill_n(previous,h,0);fill_n(stamp,h,-999);s.ok[h]=false;
        rejected=0;lastRejected=0;
    }
    bool check(int n){
        if(s.nmissing)return false;
        bool keep[N];int c=g.trim(s.proof,keep,n);
        if(c>=(int)s.best.size())return false;
        U sig=0;
        for(int i=g.m;i<n;i++)if(keep[i])sig+=mix(g.v[i]);
        if(lastRejected==sig||rejected>16)return false;
        s.st.proved++;
        Dag d=g;d.n=n;d.e=s.proof;
        Program ans;
        if(!d.schedule(ans,rng,12)&&!d.sift(ans,rng,4)){
            ++s.st.rejected;++rejected;lastRejected=sig;return false;
        }
        ++s.st.improved;s.best=move(ans);return true;
    }
    void commit(int u){
        // Reuse u's node number. Numeric order of indices need not be topological.
        for(int z=0;z<s.ns;z++){
            int i=s.stack[z];Edge e=s.proof[i];
            if(e.a==h)e.a=u;
            if(e.b==h)e.b=u;
            g.e[i]=e;
        }
        previous[u]=g.v[u];g.v[u]=g.v[h];g.e[u]=s.proof[h];stamp[u]=step;
        s.uncut();pool.change(g,u);update();
        ++s.st.neutral;
    }
    int attempt(int u,U w,int save){
        if(location[index(w)]!=-1||(w==previous[u]&&step-stamp[u]<50))return 0;
        Edge source;int count=0;
        pool.each(w,[&](Edge e){if(s.ok[e.a]&&s.ok[e.b]&&(!count++||!rng(count)))source=e;});
        if(source.a<0)return 0;
        s.st.tested++;s.ok[h]=true;s.proof[h]=source;g.v[h]=w;
        int prev;
        do{
            prev=s.ns;
            pool.each(w,[&](Edge e){
                if(e.a==e.b)return;
                if(!s.ok[e.a])s.restore(e.a,inverse(h,e,true));
                if(!s.ok[e.b])s.restore(e.b,inverse(h,e,false));
            });
            s.propagate(prev);
        }while(prev<s.ns&&s.nmissing);
        if(!s.nmissing){
            if(check(h+1)){s.uncut();return 2;}
            if(s.ns+1==s.nb){
                commit(u);return 1;
            }
        }
        s.rewind(save);s.ok[h]=false;return 0;
    }
    int moveOne(int u){
        s.cut(&u,1);
        if(!s.nmissing){
            bool win=check(h);s.uncut();return win?2:0;
        }
        int save=s.ns,missing=s.nb-save-1;
        if(missing<1||(missing>18&&rng(30))||(missing>6&&rng(3))){s.uncut();return 0;}
        // Offset order and arithmetic order independently to avoid always
        // replacing an additive subtree with its first associativity identity.
        int last=min(s.nb,1+(int)s.children[u].size()+int(rng(4)==0)*4);
        int offset=1+rng(max(1,last-1));
        for(int k=1;k<last;k++){
            int z=s.blocked[offset];if(++offset==last)offset=1;
            if(s.ok[z]||s.ban[z])continue;
            int c=rng(h),dir=rng(2)?1:-1;
            for(int j=0;j<h;j++){
                if(s.ok[c]){
                    int result=0;
                    pairs(z,c,g.v[z],g.v[c],g.lim,[&](U w,Edge){
                        if(!result)result=attempt(u,w,save);
                    });
                    if(result)return result;
                }
                c+=dir;if(c>=h)c=0;if(c<0)c=h-1;
            }
        }
        s.uncut();return 0;
    }
    Program run(const Puzzle& p,int trials){
        s.best=p.prog;Dag initial(p,s.best);
        if(initial.cost()<(int)s.best.size()){
            Program x;if(initial.sift(x,rng,50))s.best=x;
        }
        if(initial.cost()<3)return s.best;
        reset(initial);if(s.del.empty())return s.best;
        int since=0;
        for(step=0;step<trials;step++){
            if(since>1800){reset(initial);since=0;}
            int u=s.del[rng(s.del.size())];
            if(step-stamp[u]<5)continue;
            if(s.children[u].size()>3&&rng(6))continue;
            ++since;
            int status=moveOne(u);
            if(status==2){
                initial=Dag(p,s.best);reset(initial);since=0;
                if(s.del.empty())break;
            }else if(status==1){
                // Probe several lost dependencies immediately after an exchange.
                for(int rep=0;rep<4;rep++){
                    int j=s.del[rng(s.del.size())];
                    if(j==u)continue;
                    s.cut(&j,1);bool found=check(h);s.uncut();
                    if(found){initial=Dag(p,s.best);reset(initial);since=0;break;}
                }
                if(s.del.empty())break;
            }
        }
        return s.best;
    }
};

