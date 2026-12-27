"""Quick exact kickmix.so primitive measurement for ALIEN_INVSQRT_THEORY.md calibration:
Measures exact (num_qubits, static_toffolis, mean_toffolis) in Google's official kickmix.so for:
  1. ANF/kickmix init_lookup + del_lookup for address widths n = 6, 7, 8, 9 (64, 128, 256, 512 rows, 15-bit words).
  2. Exact in-place adder costs (km.iadd with unlimited vs capped qubits) for widths w = 6, 7, 8, 15, 16, 18.
  3. Exact 3-bit k-shift streamed alignment cost for L = 16 and L = 26.
"""
import sys
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix")
import kickmix as km
import numpy as np


def measure_lookup(n_addr: int, word_bits: int = 15):
    rng = np.random.default_rng(42 + n_addr)
    tbl = [int(x) for x in rng.integers(0, 1 << word_bits, size=(1 << n_addr))]
    b = km.CircuitBuilder()
    addr = b.create_quantum_register(n_addr, "a")
    out = b.alloc_qubits(word_bits)
    b.init_lookup(addr, out, tbl)
    c_fwd = b.finish_circuit()
    st_f = c_fwd.operation_statistics()

    b2 = km.CircuitBuilder()
    addr2 = b2.create_quantum_register(n_addr, "a")
    out2 = b2.alloc_qubits(word_bits)
    b2.init_lookup(addr2, out2, tbl)
    b2.del_lookup(addr2, out2, tbl)
    b2.free(out2)
    c_rt = b2.finish_circuit()
    st_rt = c_rt.operation_statistics()
    sim = km.Simulator(batch_size=256, counting_operations=True, seed=123)
    sim.do(c_rt)
    mean_rt = sim.operation_statistics().num_toffoli_like / 256.0
    print(
        f"km.lookup n={n_addr} (N={1<<n_addr:3d}, w={word_bits}): "
        f"fwd_Q={c_fwd.num_qubits:2d} (extra_anc={c_fwd.num_qubits - n_addr - word_bits:2d}), "
        f"fwd_Tof={st_f.num_toffoli_like:4d} | rt_Q={c_rt.num_qubits:2d}, "
        f"rt_static_Tof={st_rt.num_toffoli_like:4d}, rt_mean_Tof={mean_rt:6.1f}, "
        f"del_mean_Tof={mean_rt - st_f.num_toffoli_like:5.1f}",
        flush=True,
    )


def measure_iadd(w: int):
    b = km.CircuitBuilder()
    a = b.create_quantum_register(w, "a")
    t = b.create_quantum_register(w, "t")
    b.iadd(a, target=t)
    c = b.finish_circuit()
    st = c.operation_statistics()

    b2 = km.CircuitBuilder()
    b2.set_max_qubits(2 * w + 2)
    a2 = b2.create_quantum_register(w, "a")
    t2 = b2.create_quantum_register(w, "t")
    b2.iadd(a2, target=t2)
    c2 = b2.finish_circuit()
    st2 = c2.operation_statistics()
    print(
        f"km.iadd w={w:2d}: uncap_Q={c.num_qubits:2d} (+{c.num_qubits-2*w:2d} anc) Tof={st.num_toffoli_like:2d} | "
        f"cap(+2anc)_Q={c2.num_qubits:2d} Tof={st2.num_toffoli_like:2d}",
        flush=True,
    )


if __name__ == "__main__":
    print("=== OFFICIAL KICKMIX.SO PRIMITIVE MEASUREMENTS ===", flush=True)
    for n in [5, 6, 7, 8, 9]:
        measure_lookup(n, 15)
    print("---", flush=True)
    for w in [6, 7, 8, 14, 16, 18]:
        measure_iadd(w)
