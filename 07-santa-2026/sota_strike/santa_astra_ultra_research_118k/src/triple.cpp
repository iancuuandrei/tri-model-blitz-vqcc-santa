// Joint inverse three-symbol graphs. For every candidate central symbol
// enumerate its arithmetic neighbours. Include every orientation, all old
// rules, both peripheral links and all triangles within a surviving tuple.
// This is a bounded *class* of triples, not an unrestricted 3-value proof.
#include "twocut.h"
#include "pressure.h"
struct Branch{int idx;ll v;Cross link;};
struct Three{
    Dag g; string tag;
    Closure c;Deck t;
    int a0,a1,a2;
    vector<Rule> ext;
    long long sizes=0,pairs=0,touched=0,stages=0,checked=0,singles=0,opens=0,quad=0,valid=0,legal=0;
    int biggest=0;
    set<vector<ll>> outputs;
    Three(Dag d,string name):g(move(d)),tag(name),c(g),t(c),a0(g.n),a1(a0+1),a2(a1+1){
        assert(c.locked()==c.hmask && a2<MAXD);ext.reserve(100);
    }
    void addcard(const Choice& z,int dest){
        for(int j=z.start;j<z.end;j++){
            auto [u,a,b,o]=t.pool[j];
            ext.push_back({u==a0?dest:u,a==a0?dest:a,b==a0?dest:b,o});
        }
    }
    void addcross(const Cross& cr,int x,int y){
        auto name=[&](int i){return i==a0?x:i==a1?y:i;};
        for(int j=0;j<cr.n;j++){
            auto [z,a,b,o]=cr.rules[j];
            ext.push_back({name(z),name(a),name(b),o});
        }
    }
    bool ready(int d){
        Set have=t.known0[d];int pending[MAXD],k=0;
        for(;;){
           bool any=false;
           for(auto [z,a,b,o]:ext)if(!have[z]&&z!=d&&have[a]&&have[b]){
              have[z]=1;any=true;if(z<g.n)pending[k++]=z;
           }
           if(!any)return false;
           while(k){
              int i=pending[--k];
              for(auto [a,z]:t.arcs[i])if(have[a] && z!=d && !have[z]){
                 have[z]=1;pending[k++]=z;
              }
           }
           if((g.target&have)==g.target)return true;
        }
    }
    void admit(const Choice &x,const Choice &y,const Choice &z,const Set& omit){
        Dag h=g;h.v[h.n++]=x.value;h.v[h.n++]=y.value;h.v[h.n++]=z.value;
        if(!c.realize(h,omit,ext))return;
        valid++;
        vector<ll> newv;
        for(int i:h.order)newv.push_back(h.v[i]);
        sort(newv.begin(),newv.end());if(!outputs.insert(newv).second)return;
        if(outputs.size()>80)return;
        string stem="results/"+g.id+"_"+tag+"_"+to_string(outputs.size());
        ofstream f(stem+".dag");
        f<<g.s<<" "<<g.m<<" "<<h.length()<<" "<<g.k<<" "<<g.lim<<"\n";
        for(int u=0;u<g.s;u++)f<<g.v[u]<<" ";
        f<<"\n";for(ll z:g.t)f<<z<<" ";f<<"\n";
        int pos[MAXD];iota(pos,pos+MAXD,0);
        int j=g.s;
        for(int u:h.order){
           auto [a,b,o]=h.e[u];pos[u]=j++;f<<o<<" "<<pos[a]<<" "<<pos[b]<<" "<<h.v[u]<<"\n";
        }
        f.close();
        if(h.replay(stem+".json")<=48){legal++;return;}
        Sched sc;
        if(sc.solve(h,0,48,5000) && h.replay(stem+".json")<=48){legal++;return;}
        auto rec=pack(h,48,3,20000,810131);
        if(!rec.excess && h.replay(stem+".json")<=48)legal++;
    }
    void consider(const Choice& x,const Choice& y,const Choice& z,const Cross &xy,const Cross& xz){
        if(y.value==z.value)return;
        // Cheaper than constructing all three-column equations in most cases.
        const ll a=x.value,b=y.value,d=z.value;
        const int rel=x.rels+y.rels+z.rels+xy.rels+xz.rels;
        pairs++;
        // Detect all contacts between the leaves, including a third new operand.
        Cross yz;
        yz.join(t,b,d);
        vector<Rule> tri;
        bool triple=a+b==d||a+d==b||b+d==a||(__int128)a*b==d||(__int128)a*d==b||(__int128)b*d==a;
        int allrels=rel+yz.rels+int(triple);
        if(allrels<5)return;
        if(triple){
           auto add=[&](int u,int p,int q,char op){tri.push_back({u,p,q,op});};
           if(a+b==d)triangle(a2,a0,a1,'+',add);
           if(a+d==b)triangle(a1,a0,a2,'+',add);
           if(b+d==a)triangle(a0,a1,a2,'+',add);
           if((__int128)a*b==d)triangle(a2,a0,a1,'*',add);
           if((__int128)a*d==b)triangle(a1,a0,a2,'*',add);
           if((__int128)b*d==a)triangle(a0,a1,a2,'*',add);
        }
        touched++;
        Set u=x.make,v=y.make,w=z.make;
        for(int j=0;j<2;j++){
           u|=(v&xy.toX)|(w&xz.toX);
           v|=(u&xy.toY)|(w&yz.toX);
           w|=(u&xz.toY)|(v&yz.toY);
           if(triple){u|=v&w;v|=u&w;w|=u&v;}
        }
        Set F=(u&x.open)|(v&y.open)|(w&z.open)|(u&v&xy.out)|(u&w&xz.out)|(v&w&yz.out);
        if(F.count()<4)return;
        stages++;
        ext.clear();addcard(x,a0);addcard(y,a1);addcard(z,a2);
        addcross(xy,a0,a1);addcross(xz,a0,a2);addcross(yz,a1,a2);
        ext.insert(ext.end(),tri.begin(),tri.end());
        int usable[MAXD],n=0,left=F.count();
        for(int i=F._Find_first();i<g.n;i=F._Find_next(i)){
           left--;singles++;
           if(ready(i)){usable[n++]=i;opens++;}
           if(n+left<4)return;
        }
        if(n<4)return;
        checked++;
        for(int i=3;i<n;i++)for(int j=2;j<i;j++)for(int k=1;k<j;k++)for(int l=0;l<k;l++){
           Set mask;mask.set(usable[i]);mask.set(usable[j]);mask.set(usable[k]);mask.set(usable[l]);
           quad++;admit(x,y,z,mask);
        }
    }
    void anchored(int stride){
        vector<Branch> nb;vector<ll> vals;Choice blank;
        for(int i=0;i<t.card.size();i+=stride){
            const auto& center=t.card[i];
            ll x=center.value;
            nb.clear();vals.clear();
            auto add=[&](ll v,char,bool){if(v!=x && t.old.get(v)<0)vals.push_back(v);};
            for(int q:c.all)pair_ops(x,g.v[q],g.lim,add);
            if(x+x<=g.lim)add(x+x,'+',false);
            if((__int128)x*x<=g.lim)add(x*x,'*',false);
            if(x%2==0)add(x/2,'+',true);
            ll root=ll(sqrt((long double)x)+0.5L);
            if(root*root==x)add(root,'*',true);
            sort(vals.begin(),vals.end());vals.erase(unique(vals.begin(),vals.end()),vals.end());
            for(ll v:vals){
                int j=t.lookup.get(v);
                if(j<0){
                   int k=0;
                   pair_ops(x,v,g.lim,[&](ll y,char,bool){k+=t.old.get(y)>=0;});
                   if(k<1 || (k<2 && !(v+v==x || x+x==v || (__int128)x*x==v || (__int128)v*v==x)))continue;
                }
                Branch b;b.idx=j;b.v=v;b.link.join(t,x,v);
                if(j<0 && b.link.rels<2)continue;
                nb.push_back(move(b));
            }
            sizes+=nb.size();biggest=max(biggest,int(nb.size()));
            for(int j=1;j<nb.size();j++){
              auto &p=nb[j];
              Choice dummy;dummy.value=p.v;
              const Choice &y=p.idx<0?dummy:t.card[p.idx];
              for(int k=0;k<j;k++){
                 auto &q=nb[k];
                 blank.value=q.v;
                 const Choice &z=q.idx<0?blank:t.card[q.idx];
                 consider(center,y,z,p.link,q.link);
              }
            }
        }
    }
};
int main(int argc,char**argv){
   string inp=argc>1?argv[1]:"cohort.txt";int stride=argc>2?atoi(argv[2]):1;
   string tag=argc>3?argv[3]:"triple";
   cout<<"id,n,centers,links,maxdegree,tuples,qualified,possible,singles,opens,joint,quad_checks,relaxed,distinct,legal,seconds\n";
   vector<string> ids=inp.ends_with(".txt")?names(inp):vector<string>{inp};
   for(auto id:ids){
     double start=seconds();Dag g;g.read(id);g.trim();Three m(g,tag);
     m.anchored(stride);
     cout<<id<<","<<g.length()<<","<<m.t.card.size()<<","<<m.sizes<<","<<m.biggest<<","<<m.pairs<<","<<m.touched<<","<<m.stages<<","<<m.singles<<","<<m.opens<<","<<m.checked<<","<<m.quad<<","<<m.valid<<","<<m.outputs.size()<<","<<m.legal<<","<<seconds()-start<<endl;
   }
}
