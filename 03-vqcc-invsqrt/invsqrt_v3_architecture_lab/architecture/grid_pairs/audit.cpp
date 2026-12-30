// SPDX-License-Identifier: Apache-2.0
// Independent gate replay. Controls are cubes on immutable input bits.
// Evolve all 2^22 two-bit permutations, rather than one test per address.
// Check ANDC's precondition, ANDE's equality and every wire on reversal.
#include <cstdint>
#include <cassert>
#include <array>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <bit>
using namespace std;
using U=uint32_t;
struct Op{uint8_t kind,a,b,c;};
struct Cube{U mask=0,bits=0;};
struct Audit{
    int hi,lo,n;
    U full,empty;
    int target[2];
    array<Cube,36> initial{},state{};
    long long price=0,steps=0,hmr=0;
    int active=0,peak=0,fan=0;
    vector<uint8_t> table;
    static int line(int i){return i<15?i:i+12;}
    Audit(int j,int arity):hi(j),lo(j+1-arity),n(24-arity),full((1u<<n)-1),empty(arity==2?228:2),table(1<<n,empty){
        target[0]=line(lo);target[1]=arity==1?-1:line(hi);
        int k=0;
        for(int i=0;i<17;++i)if(i<lo||i>hi){
            initial[line(i)]={1u<<k,1u<<k};++k;
        }
        for(int i=15;i<=21;++i){initial[i]={1u<<k,1u<<k};++k;}
        assert(k==n);state=initial;
    }
    void op(Op gate){
        int kind=gate.kind,a=gate.a,b=gate.b,c=gate.c;
        assert(a<36&&b<36&&c<36);
        ++steps;
        if(kind==2&&a==target[0]&&b==target[1]){
            assert(fan==0||fan==2);
            fan=fan?0:1;return;
        }
        assert(state[a].mask&&fan!=2);
        Cube p=state[a];
        bool mixed=kind==3&&state[b].mask;
        if(fan){assert(mixed&&c==target[0]);fan=2;}
        if(kind==1){
            assert(a<29&&popcount(p.mask)==1);state[a].bits^=p.mask;
        }else if(kind==5||kind==6){
            assert(c>=29&&a!=b&&a!=c&&b!=c&&state[b].mask&&!(p.mask&state[b].mask));
            Cube q{p.mask|state[b].mask,p.bits|state[b].bits};
            if(kind==5){
                assert(!state[c].mask);
                state[c]=q;++price;peak=max(peak,++active);
            }else{
                assert(state[c].mask==q.mask&&state[c].bits==q.bits);
                state[c]={};++hmr;--active;++steps;
            }
        }else if(kind==2&&b>=29){
            U e=p.mask^state[b].mask;
            assert(popcount(e)==1&&(state[b].mask&p.mask)==p.mask);
            assert((state[b].bits&p.mask)==p.bits);
            state[b].bits^=e;
        }else{
            int t=(kind==2?b:c);
            assert((t==target[0]||t==target[1])&&a!=t);
            int i=t==target[1];U bit=1u<<i;
            if(mixed){
                assert(!(state[b].mask&p.mask));
                p.bits|=state[b].bits;p.mask|=state[b].mask;
                ++price;
            }else if(kind!=2){
                assert((kind==3||kind==4)&&lo<hi&&b==target[!i]);
                ++price;
            }
            // Each byte stores the image of 0,1,2,3 in 2-bit fields.
            U d=full^p.mask;
            U sub=d;
            do{
                auto& v=table[p.bits|sub];
                if(hi==lo){assert(kind==2||mixed);v^=3;}
                else if(mixed)v^=fan?255:85*bit;
                else if(kind==2)v^=85*bit;
                else if(kind==3){
                    if(i)v^=(v&85)<<1;else v^=(v&170)>>1;
                }else v=((v&85)<<1)|((v&170)>>1);
                if(!sub)break;
                sub=(sub-1)&d;
            }while(true);
        }
    }
    void clean(){
        for(int i=0;i<36;++i)assert(state[i].mask==initial[i].mask&&state[i].bits==initial[i].bits);
        assert(!active&&!fan&&peak<=7);
    }
    void check(const vector<uint64_t>& legal){
        const int width=hi+1-lo,mask=(1<<width)-1;
        for(auto v:legal){
            U q=U(v>>32),g=U(v>>17)&32767,h=U(v)&131071;
            U addr=(q<<(17-width))|((h>>(hi+1))<<lo)|(g&((1u<<lo)-1));
            U col=(g>>lo)&mask;
            if(((U(table[addr])>>(width*col))&mask)!=((h>>lo)&mask)){
                cerr<<"gate disagreement at H="<<h<<", g="<<g<<" bit "<<hi<<"\n";abort();
            }
        }
    }
};
int main(int argc,char** argv){
    ifstream in("legal.u64",ios::binary|ios::ate);assert(in);
    vector<uint64_t> legal(in.tellg()/8);in.seekg(0);
    in.read((char*)legal.data(),legal.size()*8);assert(in&&legal.size()==2350090);
    ofstream log("audit.csv");
    log<<"type,j,forward,reverse,gate_records,expanded_ops,peak,measurements,distinct,signals\n";
    for(int width:{2,1})for(int j=15;j>=max(width-1,argc==1?0:stoi(argv[1]));j-=width){
        string label=width==2?"pair":"solo";
        string name=label+(j<10?"0":"")+to_string(j);
        ifstream f(name+".ops",ios::binary|ios::ate);assert(f&&f.tellg()%4==0);
        vector<Op> program(f.tellg()/4);f.seekg(0);
        f.read((char*)program.data(),program.size()*4);assert(f);
        Audit a(j,width);
        for(Op g:program)a.op(g);
        a.clean();a.check(legal);
        if(width==2){
            ofstream out(name+".map",ios::binary);
            out.write((char*)a.table.data(),a.table.size());assert(out);
        }
        auto fw=a.price;
        for(auto it=program.rbegin();it!=program.rend();++it){
            Op g=*it;if(g.kind>=5)g.kind=11-g.kind;
            a.op(g);
        }
        a.clean();
        for(auto v:a.table)assert(v==a.empty);
        assert(fw*2==a.price);
        log<<label<<","<<j<<","<<fw<<","<<(a.price-fw)<<","<<2*program.size()<<","<<a.steps<<","<<29+a.peak<<","<<a.hmr<<","<<legal.size()<<","<<a.table.size()<<"\n";
        cout<<name<<" verified "<<a.price<<" products\n";
    }
}
