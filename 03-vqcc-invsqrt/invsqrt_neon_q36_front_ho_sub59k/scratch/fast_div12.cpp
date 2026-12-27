// Ultra-fast C++ exact DIV1 + DIV2 evaluator over all 3,133,452 inputs (~0.3s per call!)
// Exact bit-for-bit match with work_cr/vendor/imodel.py div1, div2_dividend, div2, quotient!
#include <cstdint>
#include <cstring>

static inline int64_t wrap_s(int64_t v, int bits) {
    int64_t m = (1LL << bits) - 1;
    v &= m;
    if (v >= (1LL << (bits - 1))) v -= (1LL << bits);
    return v;
}

// Rule encoding for DIV1 row j (j in 7..17):
//   0 = exact MAJ (s[j] == s[6] ? d7 : d6)
//   1 = d6
//   2 = ~d6
//   3 = d7
//   4 = ~d7
//   5 = const 0
//   6 = const 1
//   7 = sj
//   8 = ~sj
//   9 = s6
//  10 = ~s6
//  11 = d6 ^ d7
//  12 = d6 ^ sj
//  13 = d7 ^ sj
//  14 = d6 ^ s6
//  15 = d7 ^ s6
//  16 = d6 ^ d7 ^ 1
//  17 = sj ^ s6
//  18 = ~(sj ^ s6)
//
// Rule encoding for DIV2 row j (j in 12..18):
//   0 = exact MAJ (z[j] == 1 ? b : a)  where b = digit(p-1, j), a = digit(p-2, j)
//   1 = b (code 5 in exp44!)
//   2 = ~b
//   3 = a
//   4 = ~a
//   5 = const 0
//   6 = const 1
//   7 = zj
//   8 = ~zj
//   9 = a ^ b
//  10 = DROP row 18 (z19 = 0)
//  11 = DROP row 18 (z19 = 1)
//  12 = DROP row 18 (z19 = z18)

extern "C" __declspec(dllexport)
void eval_div12(
    int N,
    const int16_t* Q_arr,
    const int16_t* DR_arr,
    const int8_t* div1_rules,   // length 18 (indices 7..17 used)
    const int8_t* div2_rules,   // length 19 (indices 12..18 used)
    const int32_t* D_xor_arr,   // optional length N XOR onto D before DIV2 (or nullptr)
    int32_t* P_out
) {
    static const int low1[18] = {0, 2, 0, 1, 0, -2, -3, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5, -5};
    const int F1 = 5;

    for (int idx = 0; idx < N; ++idx) {
        int64_t Q = Q_arr[idx];
        int64_t U = wrap_s((int64_t)DR_arr[idx] << F1, 15 + F1);
        int s[19];
        int b[18];
        s[1] = (U < 0) ? 1 : 0;

        auto dig1 = [&](int pos, int j) -> int {
            if (pos == 13 - j) return 1;
            int i = pos - 6 + j;
            if (i >= 0 && i <= 6) return (int)((Q >> i) & 1);
            int bi = 6 - j - pos;
            if (bi >= 1 && bi <= j) return b[bi];
            return 0;
        };

        for (int j = 1; j <= 17; ++j) {
            b[j] = 1 - s[j];
            int p = low1[j];
            int64_t T = 0;
            for (int pos = p; pos < 14 - j; ++pos) {
                int d = dig1(pos, j);
                if (d) T += (1LL << (pos + F1));
            }
            int cin = 0;
            if (j <= 2) {
                T += ((int64_t)(1 + 2 * s[j])) << (2 * (2 - j) + F1);
                cin = 0;
            } else if (j <= 5) {
                cin = dig1(p - 1, j);
            } else if (j == 6) {
                cin = s[6];
            } else {
                int rule = div1_rules[j];
                int d7 = dig1(-7, j);
                int d6 = dig1(-6, j);
                int sj = s[j];
                int s6 = s[6];
                if (rule == 0) {
                    cin = (j <= 16) ? ((sj == s6) ? d7 : d6) : d6;
                } else if (rule == 1) cin = d6;
                else if (rule == 2) cin = 1 - d6;
                else if (rule == 3) cin = d7;
                else if (rule == 4) cin = 1 - d7;
                else if (rule == 5) cin = 0;
                else if (rule == 6) cin = 1;
                else if (rule == 7) cin = sj;
                else if (rule == 8) cin = 1 - sj;
                else if (rule == 9) cin = s6;
                else if (rule == 10) cin = 1 - s6;
                else if (rule == 11) cin = d6 ^ d7;
                else if (rule == 12) cin = d6 ^ sj;
                else if (rule == 13) cin = d7 ^ sj;
                else if (rule == 14) cin = d6 ^ s6;
                else if (rule == 15) cin = d7 ^ s6;
                else if (rule == 16) cin = 1 ^ d6 ^ d7;
                else if (rule == 17) cin = sj ^ s6;
                else if (rule == 18) cin = 1 ^ sj ^ s6;
            }
            int64_t ext = 0;
            if (j == 5) ext = ((int64_t)(1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1LL << (F1 - 2));
            else if (j == 6) ext = (int64_t)(1 ^ s[5] ^ s[4]) << (F1 - 3);
            else if (j == 7) ext = ((int64_t)(s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5]);

            int64_t step_val = T + ((int64_t)cin << (p + F1));
            U = U + ext + (s[j] ? step_val : -step_val);
            U = wrap_s(U, 15 - j + F1);
            s[j + 1] = (U < 0) ? 1 : 0;
        }

        // Build 18-bit signed D
        int64_t D_u = ((int64_t)(1 - s[1]) << 17);
        for (int j = 2; j <= 18; ++j) D_u |= ((int64_t)s[j] << (18 - j));
        if (D_xor_arr) D_u ^= (int64_t)D_xor_arr[idx];
        int64_t D = wrap_s(D_u, 18);

        // DIV2 (18 rows)
        int64_t V = D << 1;
        int z[20];
        z[1] = (V < 0) ? 1 : 0;
        int64_t d_bits = ((Q & 127) << 1) | 1 | (1 << 8); // 9-bit divisor d = 2*(Q-128)+257? Wait: i=0 -> 1, i=1..7 -> Q[i-1], i=8 -> 1!

        auto dig2 = [&](int pos, int j) -> int {
            int i = pos - (9 - j);
            if (i < 0 || i > 8) return 0;
            return (int)((d_bits >> i) & 1);
        };

        for (int j = 1; j <= 18; ++j) {
            if (j == 18 && div2_rules[18] >= 10) {
                int r18 = div2_rules[18];
                z[19] = (r18 == 10) ? 0 : (r18 == 11 ? 1 : z[18]);
                break;
            }
            int p = (j <= 9) ? (9 - j) : (j <= 11 ? 0 : -1);
            int64_t T2 = 0;
            int sh = 9 - j;
            // T2 = sum_{pos=p..18} dig2(pos, j) << (pos + 1)
            // Note: dig2(pos, j) is bit (pos - sh) of d_bits!
            // If p <= sh: all 9 bits of d_bits fit, shifted by (sh + 1)!
            if (p <= sh) {
                T2 = d_bits << (sh + 1);
            } else {
                T2 = (d_bits >> (p - sh)) << (p + 1);
            }
            int cin2 = 0;
            if (j <= 9) cin2 = 0;
            else if (j == 10) cin2 = z[10];
            else if (j == 11) cin2 = dig2(-1, j);
            else {
                int rule = div2_rules[j];
                int b2 = dig2(p - 1, j);
                int a2 = dig2(p - 2, j);
                int zj = z[j];
                if (rule == 0) cin2 = zj ? b2 : a2;
                else if (rule == 1) cin2 = b2;
                else if (rule == 2) cin2 = 1 - b2;
                else if (rule == 3) cin2 = a2;
                else if (rule == 4) cin2 = 1 - a2;
                else if (rule == 5) cin2 = 0;
                else if (rule == 6) cin2 = 1;
                else if (rule == 7) cin2 = zj;
                else if (rule == 8) cin2 = 1 - zj;
                else if (rule == 9) cin2 = a2 ^ b2;
            }
            int64_t ext2 = (j == 12) ? (z[11] ^ (Q & 1)) : 0;
            int64_t step2 = T2 + ((int64_t)cin2 << (p + 1));
            V = V + ext2 + (z[j] ? step2 : -step2);
            V = wrap_s(V, ((j == 1) ? 18 : (19 - j)) + 1);
            z[j + 1] = (V < 0) ? 1 : 0;
        }

        // Quotient P
        int64_t P = -(int64_t)(z[1] << 18);
        for (int j = 2; j <= 19; ++j) {
            if (!z[j]) P += (1LL << (19 - j));
        }
        P_out[idx] = (int32_t)P;
    }
}
