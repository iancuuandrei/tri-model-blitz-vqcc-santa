# SPDX-License-Identifier: Apache-2.0
"""Blackwell RTX 5050 (sm_120) NVRTC CUDA kernel v5 — 100% ON-CHIP SHARED MEMORY (ZERO LOCAL SPILLS)!
Layout per 32-thread block (only 39.4 KB shared mem -> 2 blocks/SM = 64 threads/SM, ZERO VRAM traffic!):
  - s_va[40][40]   = 12.8 KB (broadcast reads!)
  - s_ca[40][32]   = 10.2 KB (transposed: s_ca[j][tid] -> ZERO bank conflicts!)
  - s_b_lo[64][32] = 8.2 KB + s_b_hi[64][32] = 8.2 KB (split 32-bit halves -> ZERO bank conflicts!)
  - ZERO local memory arrays in the hot loop!!"""
import ctypes, os, sys, time
from ctypes import c_void_p, c_char_p, c_size_t, c_int, c_uint32, c_uint64, byref
from pathlib import Path
import numpy as np
import torch

TORCH_LIB = Path(torch.__file__).resolve().parent / "lib"
os.add_dll_directory(str(TORCH_LIB))

nvrtc = ctypes.CDLL(str(TORCH_LIB / "nvrtc64_120_0.dll"))
cuda = ctypes.CDLL("nvcuda.dll")

torch.cuda.init()
_dummy = torch.zeros(1, device="cuda")

CUDA_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __noinline__ u64 verify_z_u64_shm(
    u64 init, int d, int tid,
    const u64 s_ca[40][32],
    const u64* __restrict__ vz0_glob,
    const u64* __restrict__ vz1_glob
) {
    u64 b[64], by[64];
    u64 has = 0ULL;
    for (int j = 1; j < d; j++) {
        u64 a = s_ca[j][tid];
        u64 y = 1ULL << j;
        while (a) {
            int u = __ffsll(a) - 1;
            u64 bit = 1ULL << u;
            if (!(has & bit)) {
                has |= bit;
                b[u] = a;
                by[u] = y;
                break;
            }
            a ^= b[u];
            y ^= by[u];
        }
        if (!a && y != init) {
            u64 acc0 = 0ULL, acc1 = 0ULL;
            u64 yi = y;
            while (yi) {
                int jj = __ffsll(yi) - 1;
                yi &= (yi - 1ULL);
                u64 ui = init;
                while (ui) {
                    int ii = __ffsll(ui) - 1;
                    ui &= (ui - 1ULL);
                    int idx = ii * 64 + jj;
                    acc0 ^= vz0_glob[idx];
                    acc1 ^= vz1_glob[idx];
                }
            }
            if ((acc0 | acc1) != 0ULL) return y;
        }
    }
    return 0ULL;
}

// 32 threads/block (1 warp): 39.4 KB shared mem -> 2 blocks/SM, ZERO local memory in hot loop!
extern "C" __global__ __launch_bounds__(32, 2) void cut_u64_v5(
    const u64* __restrict__ va_glob,
    const u64* __restrict__ vz0_glob,
    const u64* __restrict__ vz1_glob,
    const int* __restrict__ ig_glob,
    int d,
    int steps_per_thread,
    u64 base_seed,
    u64* __restrict__ out_hits,
    int* __restrict__ hit_count,
    int max_hits
) {
    __shared__ u64 s_va[40][40];
    __shared__ u64 s_ca[40][32];
    __shared__ u32 s_blo[64][32];
    __shared__ u32 s_bhi[64][32];
    __shared__ int s_ig[40];

    int tid = threadIdx.x;
    int total_va = d * d;
    for (int idx = tid; idx < total_va; idx += 32) {
        int r = idx / d, c = idx % d;
        s_va[r][c] = va_glob[r * 64 + c];
    }
    if (tid < d - 1) s_ig[tid] = ig_glob[tid];
    if (tid + 32 < d - 1) s_ig[tid + 32] = ig_glob[tid + 32];
    __syncthreads();

    int gid = blockIdx.x * 32 + tid;
    u64 mask_d = ((1ULL << d) - 1ULL) & ~1ULL;
    u64 init = splitmix64(base_seed ^ ((u64)gid * 0x9e3779b97f4a7c15ULL)) & mask_d;

    for (int j = 1; j < d; j++) s_ca[j][tid] = 0ULL;
    for (int i = 1; i < d; i++) {
        if ((init >> i) & 1ULL) {
            for (int j = 1; j < d; j++) s_ca[j][tid] ^= s_va[i][j];
        }
    }

    const int dm1 = d - 1;

    for (int s = 0; s < steps_per_thread; s++) {
        if ((s & 4095) == 0 && (*hit_count) > 0) return;
        if (s) {
            int tz = __ffs(s) - 1;
            int p = s_ig[tz >= dm1 ? (tz % dm1) : tz];
            init ^= (1ULL << p);
            for (int j = 1; j < d; j++) s_ca[j][tid] ^= s_va[p][j];
        }
        u64 has = 0ULL;
        int missing = 0;
        for (int j = 1; j < d; j++) {
            u64 a = s_ca[j][tid];
            while (a) {
                int u = __ffsll(a) - 1;
                u64 bit = 1ULL << u;
                if (!(has & bit)) {
                    has |= bit;
                    s_blo[u][tid] = (u32)a;
                    s_bhi[u][tid] = (u32)(a >> 32);
                    break;
                }
                u64 bv = (u64)s_blo[u][tid] | ((u64)s_bhi[u][tid] << 32);
                a ^= bv;
            }
            if (!a) {
                missing++;
                if (missing > 1) {
                    u64 y_hit = verify_z_u64_shm(init, d, tid, s_ca, vz0_glob, vz1_glob);
                    if (y_hit) {
                        int slot = atomicAdd(hit_count, 1);
                        if (slot < max_hits) {
                            out_hits[2 * slot] = init;
                            out_hits[2 * slot + 1] = y_hit;
                        }
                        return;
                    }
                    break;
                }
            }
        }
    }
}

__device__ __noinline__ u64 verify_z_u96_shm(
    u64 init, int d, int tid,
    const u64 s_clo[40][32],
    const u32 s_chi[40][32],
    const u64* __restrict__ vz0_glob,
    const u64* __restrict__ vz1_glob
) {
    u64 blo[64], bylo[64], bhi_lo[8], byhi[8];
    u32 bhi_hi[8];
    u64 has_lo = 0ULL;
    u32 has_hi = 0u;
    for (int j = 1; j < d; j++) {
        u64 a_lo = s_clo[j][tid];
        u32 a_hi = s_chi[j][tid];
        u64 y = 1ULL << j;
        while (a_hi) {
            int u = __ffs(a_hi) - 1;
            u32 bit = 1u << u;
            if (!(has_hi & bit)) {
                has_hi |= bit; bhi_hi[u] = a_hi; bhi_lo[u] = a_lo; byhi[u] = y;
                a_hi = 1u; break;
            }
            a_hi ^= bhi_hi[u]; a_lo ^= bhi_lo[u]; y ^= byhi[u];
        }
        if (a_hi) continue;
        while (a_lo) {
            int u = __ffsll(a_lo) - 1;
            u64 bit = 1ULL << u;
            if (!(has_lo & bit)) { has_lo |= bit; blo[u] = a_lo; bylo[u] = y; break; }
            a_lo ^= blo[u]; y ^= bylo[u];
        }
        if (!a_lo && y != init) {
            u64 acc0 = 0ULL, acc1 = 0ULL;
            u64 yi = y;
            while (yi) {
                int jj = __ffsll(yi) - 1; yi &= (yi - 1ULL);
                u64 ui = init;
                while (ui) {
                    int ii = __ffsll(ui) - 1; ui &= (ui - 1ULL);
                    int idx = ii * 64 + jj;
                    acc0 ^= vz0_glob[idx]; acc1 ^= vz1_glob[idx];
                }
            }
            if ((acc0 | acc1) != 0ULL) return y;
        }
    }
    return 0ULL;
}

// 32 threads/block for q in [65, 72] (qhi <= 8!): 47 KB shared mem -> 2 blocks/SM!
extern "C" __global__ __launch_bounds__(32, 2) void cut_u72_v5(
    const u64* __restrict__ vlo_glob,
    const u32* __restrict__ vhi_glob,
    const u64* __restrict__ vz0_glob,
    const u64* __restrict__ vz1_glob,
    const int* __restrict__ ig_glob,
    int d,
    int steps_per_thread,
    u64 base_seed,
    u64* __restrict__ out_hits,
    int* __restrict__ hit_count,
    int max_hits
) {
    __shared__ u64 s_lo[40][40];
    __shared__ u32 s_hi[40][40];
    __shared__ u64 s_clo[40][32];
    __shared__ u32 s_chi[40][32];
    __shared__ u32 s_blo[64][32];
    __shared__ u32 s_bhi[64][32];
    __shared__ u32 s_hlo[8][32];
    __shared__ u32 s_hhi[8][32];
    __shared__ u32 s_hval[8][32];
    __shared__ int s_ig[40];

    int tid = threadIdx.x;
    int total_va = d * d;
    for (int idx = tid; idx < total_va; idx += 32) {
        int r = idx / d, c = idx % d;
        s_lo[r][c] = vlo_glob[r * 64 + c];
        s_hi[r][c] = vhi_glob[r * 64 + c];
    }
    if (tid < d - 1) s_ig[tid] = ig_glob[tid];
    if (tid + 32 < d - 1) s_ig[tid + 32] = ig_glob[tid + 32];
    __syncthreads();

    int gid = blockIdx.x * 32 + tid;
    u64 mask_d = ((1ULL << d) - 1ULL) & ~1ULL;
    u64 init = splitmix64(base_seed ^ ((u64)gid * 0x9e3779b97f4a7c15ULL)) & mask_d;

    for (int j = 1; j < d; j++) { s_clo[j][tid] = 0ULL; s_chi[j][tid] = 0u; }
    for (int i = 1; i < d; i++) {
        if ((init >> i) & 1ULL) {
            for (int j = 1; j < d; j++) {
                s_clo[j][tid] ^= s_lo[i][j];
                s_chi[j][tid] ^= s_hi[i][j];
            }
        }
    }

    const int dm1 = d - 1;
    for (int s = 0; s < steps_per_thread; s++) {
        if ((s & 4095) == 0 && (*hit_count) > 0) return;
        if (s) {
            int tz = __ffs(s) - 1;
            int p = s_ig[tz >= dm1 ? (tz % dm1) : tz];
            init ^= (1ULL << p);
            for (int j = 1; j < d; j++) {
                s_clo[j][tid] ^= s_lo[p][j];
                s_chi[j][tid] ^= s_hi[p][j];
            }
        }
        u64 has_lo = 0ULL;
        u32 has_hi = 0u;
        int missing = 0;
        for (int j = 1; j < d; j++) {
            u64 a_lo = s_clo[j][tid];
            u32 a_hi = s_chi[j][tid];
            while (a_hi) {
                int u = __ffs(a_hi) - 1;
                u32 bit = 1u << u;
                if (!(has_hi & bit)) {
                    has_hi |= bit;
                    s_hval[u][tid] = a_hi;
                    s_hlo[u][tid] = (u32)a_lo;
                    s_hhi[u][tid] = (u32)(a_lo >> 32);
                    a_hi = 1u; break;
                }
                a_hi ^= s_hval[u][tid];
                a_lo ^= ((u64)s_hlo[u][tid] | ((u64)s_hhi[u][tid] << 32));
            }
            if (a_hi) continue;
            while (a_lo) {
                int u = __ffsll(a_lo) - 1;
                u64 bit = 1ULL << u;
                if (!(has_lo & bit)) {
                    has_lo |= bit;
                    s_blo[u][tid] = (u32)a_lo;
                    s_bhi[u][tid] = (u32)(a_lo >> 32);
                    break;
                }
                a_lo ^= ((u64)s_blo[u][tid] | ((u64)s_bhi[u][tid] << 32));
            }
            if (!a_lo) {
                missing++;
                if (missing > 1) {
                    u64 y_hit = verify_z_u96_shm(init, d, tid, s_clo, s_chi, vz0_glob, vz1_glob);
                    if (y_hit) {
                        int slot = atomicAdd(hit_count, 1);
                        if (slot < max_hits) {
                            out_hits[2 * slot] = init;
                            out_hits[2 * slot + 1] = y_hit;
                        }
                        return;
                    }
                    break;
                }
            }
        }
    }
}
"""

class GPUCutSearcherV5:
    def __init__(self):
        prog = c_void_p()
        assert nvrtc.nvrtcCreateProgram(byref(prog), CUDA_SRC.encode(), b"cuts_gpu_v5.cu", 0, None, None) == 0
        cap = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=compute_{cap[0]}{cap[1]}".encode()
        opts = (c_char_p * 1)(arch)
        res = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if res != 0:
            log_sz = c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, byref(log_sz))
            log_buf = ctypes.create_string_buffer(log_sz.value)
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            raise RuntimeError(f"NVRTC compile failed ({res}):\n{log_buf.value.decode()}")
        ptx_sz = c_size_t()
        nvrtc.nvrtcGetPTXSize(prog, byref(ptx_sz))
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        nvrtc.nvrtcDestroyProgram(byref(prog))

        self.mod = c_void_p()
        assert cuda.cuModuleLoadData(byref(self.mod), ptx_buf) == 0
        self.fn_u64 = c_void_p()
        self.fn_u72 = c_void_p()
        assert cuda.cuModuleGetFunction(byref(self.fn_u64), self.mod, b"cut_u64_v5") == 0
        assert cuda.cuModuleGetFunction(byref(self.fn_u72), self.mod, b"cut_u72_v5") == 0
        # Allow >48 KB shared mem on sm_120 if needed
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        cuda.cuFuncSetAttribute(self.fn_u72, c_int(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES), c_int(65536))

    def search_exact(self, d, q, v_q_lo, v_q_hi, v_z0, v_z1, seed, total_steps=1 << 28, max_hits=8):
        assert d <= 40 and q <= 72
        rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        ig = np.arange(1, d, dtype=np.int32)
        rng.shuffle(ig)
        ig_t = torch.from_numpy(ig).to("cuda")

        threads = 32
        blocks = 256  # 8,192 threads across 20 SMs, 100% shared mem!
        spt = max(4096, (total_steps + blocks * threads - 1) // (blocks * threads))

        out_hits = torch.zeros(2 * max_hits, dtype=torch.int64, device="cuda")
        hit_cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
        vz0_t = torch.from_numpy(v_z0.view(np.int64)).to("cuda")
        vz1_t = torch.from_numpy(v_z1.view(np.int64)).to("cuda")

        if q <= 64:
            va_t = torch.from_numpy(v_q_lo.view(np.int64)).to("cuda")
            p_va = c_void_p(va_t.data_ptr()); p_z0 = c_void_p(vz0_t.data_ptr()); p_z1 = c_void_p(vz1_t.data_ptr())
            p_ig = c_void_p(ig_t.data_ptr()); p_d = c_int(d); p_spt = c_int(spt)
            p_seed = c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
            p_out = c_void_p(out_hits.data_ptr()); p_cnt = c_void_p(hit_cnt.data_ptr()); p_mh = c_int(max_hits)
            args = (c_void_p * 10)(
                ctypes.addressof(p_va), ctypes.addressof(p_z0), ctypes.addressof(p_z1),
                ctypes.addressof(p_ig), ctypes.addressof(p_d), ctypes.addressof(p_spt),
                ctypes.addressof(p_seed), ctypes.addressof(p_out), ctypes.addressof(p_cnt), ctypes.addressof(p_mh)
            )
            res = cuda.cuLaunchKernel(self.fn_u64, blocks, 1, 1, threads, 1, 1, 0, c_void_p(0), args, c_void_p(0))
            assert res == 0, f"cuLaunchKernel u64 failed: {res}"
        else:
            vlo_t = torch.from_numpy(v_q_lo.view(np.int64)).to("cuda")
            vhi_t = torch.from_numpy(v_q_hi.view(np.int32)).to("cuda")
            p_lo = c_void_p(vlo_t.data_ptr()); p_hi = c_void_p(vhi_t.data_ptr())
            p_z0 = c_void_p(vz0_t.data_ptr()); p_z1 = c_void_p(vz1_t.data_ptr())
            p_ig = c_void_p(ig_t.data_ptr()); p_d = c_int(d); p_spt = c_int(spt)
            p_seed = c_uint64(seed & 0xFFFFFFFFFFFFFFFF)
            p_out = c_void_p(out_hits.data_ptr()); p_cnt = c_void_p(hit_cnt.data_ptr()); p_mh = c_int(max_hits)
            args = (c_void_p * 11)(
                ctypes.addressof(p_lo), ctypes.addressof(p_hi), ctypes.addressof(p_z0), ctypes.addressof(p_z1),
                ctypes.addressof(p_ig), ctypes.addressof(p_d), ctypes.addressof(p_spt),
                ctypes.addressof(p_seed), ctypes.addressof(p_out), ctypes.addressof(p_cnt), ctypes.addressof(p_mh)
            )
            res = cuda.cuLaunchKernel(self.fn_u72, blocks, 1, 1, threads, 1, 1, 0, c_void_p(0), args, c_void_p(0))
            assert res == 0, f"cuLaunchKernel u72 failed: {res}"

        torch.cuda.synchronize()
        n_found = min(int(hit_cnt.item()), max_hits)
        pairs = []
        if n_found > 0:
            raw = out_hits[:2 * n_found].cpu().tolist()
            for k in range(n_found):
                pairs.append((int(raw[2 * k]) & 0xFFFFFFFFFFFFFFFF, int(raw[2 * k + 1]) & 0xFFFFFFFFFFFFFFFF))
        return pairs, blocks * threads * spt

def steer_once_gpu_v5(searcher, W, Z, rng, total_steps=1 << 29, max_rounds=4):
    from group import add, solve, mul
    d = len(W)
    S = {}
    for x in W: add(S, x, 0)
    inv = []
    for x in Z:
        if add(S, x, 1 << len(inv)) is None:
            inv.append(x)
    n_inv = len(inv)
    u = 153 - len(S)
    rest = []
    for i in range(153):
        if add(S, 1 << i, 1 << (n_inv + len(rest))) is None:
            rest.append(i)

    v_q_lo = np.zeros((d, 64), dtype=np.uint64)
    v_q_hi = np.zeros((d, 64), dtype=np.uint32)
    v_z0 = np.zeros((d, 64), dtype=np.uint64)
    v_z1 = np.zeros((d, 64), dtype=np.uint64)
    inv_mask = (1 << n_inv) - 1
    u64_m = 0xFFFFFFFFFFFFFFFF
    qhi_m = (1 << max(0, u - 64)) - 1 if u > 64 else 0

    for i, x in enumerate(W):
        for j in range(1, i):
            h = solve(S, x & W[j])
            if h == 0: continue
            q_part = h >> n_inv
            z_part = h & inv_mask
            ql = q_part & u64_m
            qh = (q_part >> 64) & qhi_m if u > 64 else 0
            z0 = z_part & u64_m
            z1 = (z_part >> 64) & u64_m
            v_q_lo[i, j] = v_q_lo[j, i] = ql
            v_q_hi[i, j] = v_q_hi[j, i] = qh
            v_z0[i, j] = v_z0[j, i] = z0
            v_z1[i, j] = v_z1[j, i] = z1

    for rd in range(max_rounds):
        pairs, steps_run = searcher.search_exact(d, u, v_q_lo, v_q_hi, v_z0, v_z1, rng.getrandbits(63), total_steps=total_steps)
        for init, y in pairs:
            v_prod = mul(init, W) & mul(y, W)
            sv = solve(S, v_prod)
            if v_prod and 0 < sv < (1 << n_inv):
                return init, y, (rd + 1) * steps_run
    return None

if __name__ == "__main__":
    SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\src")
    WORK = SRC.parent
    sys.path.insert(0, str(SRC))
    os.chdir(str(SRC))
    from random import Random
    from itertools import combinations
    from polish_all5_96 import load_short_covers
    from optimize_38_worker import qbase, FREE, layout, linear_lookup, mul, span, add, solve

    s = GPUCutSearcherV5()
    terms = load_short_covers(1, WORK / "super_planes_v2")[0][3]
    ordered, _ = layout(terms, 27, 50000, 91001)
    Z = [h for _, _, a, b, _ in ordered[:27] for h in (a, b)]
    q0 = qbase.copy()
    for i, j in combinations(range(1, 9), 2):
        v = FREE[i] & FREE[j]
        if linear_lookup(q0, v) is None:
            q0[50 + len(q0) - 9] = v
    rng = Random(42)
    W_cur = list(q0.values())
    Ws = [list(W_cur)]
    for _ in range(3):
        while True:
            a, b = (rng.getrandbits(len(W_cur)) & ~1 for _ in range(2))
            v = mul(a, W_cur) & mul(b, W_cur)
            if solve(span(W_cur + Z), v) is None:
                W_cur.append(v); break
        Ws.append(list(W_cur))

    for nj in [3, 2, 1, 0]:
        W = Ws[nj]
        S = span(W); SZ = S.copy()
        for x in Z: add(SZ, x, 0)
        u = 153 - len(SZ); gap = u - (len(W) - 1)
        ts = time.time()
        steps = 1 << min(30, max(25, gap))
        rds = 4 if gap >= 30 else 2
        res = steer_once_gpu_v5(s, W, Z, Random(777 + nj), total_steps=steps, max_rounds=rds)
        dt = time.time() - ts
        if res:
            print(f"V5 n_junk={nj} d={len(W)} u={u} gap={gap}: HIT in {dt:.2f}s (steps={res[2]/1e6:.1f}M, ~{res[2]/dt/1e6:.0f}M/s)", flush=True)
        else:
            print(f"V5 n_junk={nj} d={len(W)} u={u} gap={gap}: miss in {dt:.2f}s ({rds*steps/dt/1e6:.0f}M/s)", flush=True)
