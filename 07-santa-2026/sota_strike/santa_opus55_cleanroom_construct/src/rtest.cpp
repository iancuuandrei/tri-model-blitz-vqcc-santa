// rtest: self-test of remat.h on our own programs. For each P block, schedule its value set with fewer registers than
// 48 and report the shortest program found with 0..maxR recomputations (exact replay with that register count).
#include "remat.h"
using namespace std;
typedef unsigned long long u64;
int main(int argc, char** argv) {
    double secs = argc > 1 ? atof(argv[1]) : 1.0; int maxR = argc > 2 ? atoi(argv[2]) : 4;
    string tag;
    while (cin >> tag && tag == "P") {
        string id; int k; cin >> id >> k; vector<u64> S(k); for (auto& x : S) cin >> x;
        int m; cin >> m; vector<u64> T(m); for (auto& x : T) cin >> x;
        u64 L; int R, n; cin >> L >> R >> n;
        vector<u64> reg(R, 0), V; unordered_set<u64> seen(S.begin(), S.end());
        for (int i = 0; i < k; i++) reg[i] = S[i];
        vector<remat::Op4> prog(n);
        for (auto& I : prog) { string op; cin >> op >> I.a >> I.b >> I.d; I.op = op[0]; u64 r; remat::apply(I.op, reg[I.a], reg[I.b], L, r); reg[I.d] = r; if (seen.insert(r).second) V.push_back(r); }
        printf("%s n=%d |V|=%zu", id.c_str(), n, V.size());
        for (int RR : {48, 46, 44, 42, 40}) {
            remat::Sched s0(S, T, L, RR, 12345); vector<remat::Op4> o0; bool ok0 = s0.run(V, 0, secs, o0, &V);
            remat::Sched s1(S, T, L, RR, 777); vector<remat::Op4> o1; bool ok1 = s1.run(V, maxR, secs, o1, &V);
            printf(" | R%d: plain %s remat %s", RR, ok0 ? to_string(o0.size()).c_str() : "-", ok1 ? to_string(o1.size()).c_str() : "-");
        }
        printf("\n"); fflush(stdout);
    }
}
