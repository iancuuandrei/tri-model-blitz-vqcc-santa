// SPDX-License-Identifier: Apache-2.0
// Independent AVX-512 interpreter for the restricted ROM instruction set.
// Each lane is a contractual address. The incoming word is initialized to a
// nonzero pattern and cannot influence any controls, phase, or scratch wire.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
struct Gate {char op; int x,y,z,m;};
struct alignas(64) Bits {
    uint64_t u[8]{};
    void set(int col) {u[col/64] |= uint64_t(1)<<(col%64);}
    __m512i load() const {return _mm512_load_si512(u);}
    void store(__m512i v) {_mm512_store_si512(u,v);}
};
static void check(bool ok, const char* message) {
    if(!ok) throw runtime_error(message);
}
static bool eq(__m512i a,__m512i b) {return !_mm512_cmpneq_epi64_mask(a,b);}
int main() {
    ios::sync_with_stdio(false);cin.tie(nullptr);
    int A,B,S,L;
    cin>>A>>B>>S>>L;
    check(cin.good() && S>0 && S<=11 && A>(1<<(S-1)) && A<=(1<<S) && L==15 && B>0 && B<=10,"header");
    const int first=S+5*B;
    vector<vector<int>> word(A,vector<int>(75));
    for(auto& row:word) for(auto& w:row){cin>>w;check(w>=0&&w<(1<<B),"word");}
    vector<vector<Gate>> loaders(L);
    int ccx=0,hmr=0,maxwidth=0,maxid=0;
    for(auto& ops:loaders){
        int width,sz;cin>>width>>sz;
        check(width>=first&&width<=128&&sz>0,"layout");maxwidth=max(maxwidth,width);
        vector<bool> seen;
        for(int i=0;i<sz;i++){
            Gate g{};cin>>g.op>>g.x>>g.y>>g.z>>g.m;
            auto [op,x,y,z,m]=g;
            auto ctrl=[&](int a){return a>=0 && a<width && (a<S || a>=first);};
            check(cin.good()&&z>=0&&z<width,"gate");
            if(op=='M'){
                check(z>=first&&m>=0&&m<sz,"bad measurement");
                if(m>=int(seen.size()))seen.resize(m+1);
                check(!seen[m],"bit reused");
                seen[m]=true;maxid=max(m,maxid);hmr++;
            } else if(op=='Z'){
                check(ctrl(x)&&ctrl(y)&&x!=y&&m>=0&&m<int(seen.size())&&seen[m],"bad conditional CZ");
            } else {
                check(m==-1,"conditional data");
                check(op=='X'||op=='C'||op=='T',"unsupported");
                if(op!='X')check(ctrl(x)&&x!=z,"control");
                if(op=='T'){check(ctrl(y)&&y!=x&&y!=z,"CCX control");ccx++;}
            }
            ops.push_back(g);
        }
    }
    const auto zero=_mm512_setzero_si512();
    for(int base=0;base<A;base+=512){
        Bits valid,addr[11]{},incoming[50]{};
        alignas(64) __m512i q[128];
        for(auto& val:q)val=zero;
        for(int a=base;a<min(A,base+512);a++){
            valid.set(a-base);
            for(int j=0;j<S;j++)if((a>>j)&1)addr[j].set(a-base);
            for(int j=0;j<5*B;j++)
                if(((uint64_t(a+3)*0x91e10da5c79e7b1dULL+uint64_t(j+11)*0x9e3779b97f4a7c15ULL)>>((j*11)%63))&1)incoming[j].set(a-base);
        }
        for(int j=0;j<S;j++)q[j]=addr[j].load();
        for(int j=0;j<5*B;j++)q[S+j]=incoming[j].load();
        for(int step=0;step<2*L;step++){
            const int k=step<L?step:2*L-1-step;
            const int next=step<L?k:k-1;
            vector<Bits> phase(maxid+1);
            for(const auto& [op,x,y,z,m]:loaders[k]){
                switch(op){
                    case 'X':q[z]=_mm512_xor_si512(q[z],valid.load());break;
                    case 'C':q[z]=_mm512_xor_si512(q[z],q[x]);break;
                    case 'T':q[z]=_mm512_xor_si512(q[z],_mm512_and_si512(q[x],q[y]));break;
                    case 'M':phase[m].store(q[z]);q[z]=zero;break;
                    case 'Z':phase[m].store(_mm512_xor_si512(phase[m].load(),_mm512_and_si512(q[x],q[y])));break;
                }
            }
            for(const auto& p:phase)check(eq(p.load(),zero),"phase");
            for(int j=0;j<S;j++)check(eq(q[j],addr[j].load()),"address");
            for(int j=first;j<128;j++)check(eq(q[j],zero),"ancilla");
            for(int j=0;j<5*B;j++){
                Bits target;
                if(next>=0)for(int a=base;a<min(A,base+512);a++)
                    if((word[a][next*5+j/B]>>(j%B))&1)target.set(a-base);
                check(eq(q[S+j],_mm512_xor_si512(target.load(),incoming[j].load())),"word");
            }
        }
    }
    cout<<"{\"addresses\":"<<A<<",\"bits\":"<<B<<",\"selection_bits\":"<<S<<",\"width\":"<<maxwidth
        <<",\"ccx_per_pass\":"<<ccx<<",\"hmr_per_pass\":"<<hmr<<",\"instructions\":\"AVX512F\","
        <<"\"forward\":15,\"reverse\":15,\"word_controls\":0,\"Z_POW\":0,\"independent_phase_checks\":"
        <<2*hmr<<",\"address_steps\":"<<30*A<<",\"status\":\"PASS\"}\n";
}
