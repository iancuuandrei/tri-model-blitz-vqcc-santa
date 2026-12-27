// Optional accelerator for the serialized logical IR. Independent of Kickmix.
#include <bit>
#include <cstdint>
#include <algorithm>
#include <vector>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

using U = uint64_t;
struct Op { int32_t code, a, b, t; U angle; };
static_assert(sizeof(Op) == 24);
constexpr int L = 32;  // 2048 lanes, normally fits in private L2.
struct alignas(64) Bits {
    U v[L]{};
    bool dirty() const {
        U any = 0;
        for (auto x : v) any |= x;
        return any != 0;
    }
};

// The Python adapter range- and lifetime-checks operands while encoding.
// Return failing op + 1, or negative for an input restoration error.
extern "C" EXPORT int astra_run(const Op *ops, int length, int width, int nq,
                                int nb, const U *inputs, int n, U *phases) {
    std::vector<Bits> q(nq), feedback(nb), original(width);
    for (int base=0; base<n; base+=64*L) {
        int count = std::min(n-base, 64*L);
        std::fill(q.begin(), q.end(), Bits{});
        std::fill(feedback.begin(), feedback.end(), Bits{});
        Bits mask{};
        for (int j=0; j<count; ++j) {
            U x=inputs[base+j];
            mask.v[j/64] |= U(1) << (j%64);
            for (int i=0; i<width; ++i)
                q[i].v[j/64] |= ((x>>i)&1) << (j%64);
            phases[base+j]=0;
        }
        std::copy_n(q.begin(), width, original.begin());
        for (int pc=0; pc<length; ++pc) {
            auto [code,a,b,t,angle]=ops[pc];
            switch (code) {
                case 0: // ALLOC, FREE
                    if (q[t].dirty()) return pc+1;
                    break;
                case 1:
                    for(int i=0; i<L; ++i) q[t].v[i]^=mask.v[i];
                    break;
                case 2:
                    for(int i=0; i<L; ++i) q[t].v[i]^=q[a].v[i];
                    break;
                case 4: // clean AND
                    if (q[t].dirty()) return pc+1;
                    [[fallthrough]];
                case 3: // ordinary CCX
                case 5: // AND_DAG requires AND result on target
                    for(int i=0; i<L; ++i) q[t].v[i]^=q[a].v[i] & q[b].v[i];
                    if (code==5 && q[t].dirty()) return pc+1;
                    break;
                case 6: // branch sign from HMR
                    feedback[t]=q[a];
                    q[a]=Bits{};
                    break;
                case 7:
                    for(int i=0; i<L; ++i) feedback[t].v[i]^=q[a].v[i] & q[b].v[i];
                    break;
                case 8:
                    if (feedback[t].dirty()) return pc+1;
                    break;
                case 9:
                    for (int j=0; j<count; ++j)
                        phases[base+j]+=angle*((q[t].v[j/64]>>(j%64)) & 1);
                    break;
                default: return pc+1;
            }
        }
        for (int i=0; i<width; ++i)
            for (int j=0; j<L; ++j)
                if(q[i].v[j]!=original[i].v[j]) return -i-1;
    }
    return 0;
}
