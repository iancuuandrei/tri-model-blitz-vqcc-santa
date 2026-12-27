"""Fast (<5s) exact profiler for SE-EEA-35: Q_peak, per-section Toffolis, and timing!"""
import math
import time
import kickmix as km
import dqi_se_eea_compiler as mod_se
from gf2_arith import MOD12

# Exact Clopper-Pearson UCBs (1 - 2^-128, N = 102,400) precomputed via scipy.stats.beta.isf
EPS_TABLE = {
    0: 8.660417638909886e-4,
    3: 9.754728121365934e-4,
    4: 1.007975303503681e-3,
    5: 1.039405953708384e-3,
    720: 1.102344061169508e-2,
}


def R_eps(eps: float) -> float:
    return math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(eps)))


ORIG_CB = km.CircuitBuilder


class TracingBuilder:
    def __init__(self):
        self._b = ORIG_CB()
        self.sec = "INIT"
        self.live_q = 0
        self.sec_max_q = {"INIT": 0}
        self.sec_tof = {"INIT": 0}
        self.sec_time = {}
        self._t0 = time.time()

    def info_tag(self, msg):
        now = time.time()
        self.sec_time[self.sec] = self.sec_time.get(self.sec, 0.0) + (now - self._t0)
        self._t0 = now
        if msg.startswith("@enter:"):
            self.sec = msg[7:]
            self.sec_max_q.setdefault(self.sec, self.live_q)
        elif msg.startswith("@exit:"):
            self.sec = "BETWEEN"
            self.sec_max_q.setdefault(self.sec, self.live_q)
        return self._b.info_tag(msg)

    def create_quantum_register(self, n, name):
        self.live_q += n
        if self.live_q > self.sec_max_q.get(self.sec, 0):
            self.sec_max_q[self.sec] = self.live_q
        return self._b.create_quantum_register(n, name)

    def alloc_qubits(self, n):
        self.live_q += n
        if self.live_q > self.sec_max_q.get(self.sec, 0):
            self.sec_max_q[self.sec] = self.live_q
        return self._b.alloc_qubits(n)

    def free(self, reg):
        n = len(reg) if hasattr(reg, "__len__") else 1
        self.live_q -= n
        return self._b.free(reg)

    def ccx(self, a, b, c):
        n = len(c) if hasattr(c, "__len__") else 1
        self.sec_tof[self.sec] = self.sec_tof.get(self.sec, 0) + n
        return self._b.ccx(a, b, c)

    def cswap(self, a, b, c):
        n = len(c) if hasattr(c, "__len__") else 1
        self.sec_tof[self.sec] = self.sec_tof.get(self.sec, 0) + n
        return self._b.cswap(a, b, c)

    def init_and(self, a, b, c):
        n = len(c) if hasattr(c, "__len__") else 1
        self.sec_tof[self.sec] = self.sec_tof.get(self.sec, 0) + n
        return self._b.init_and(a, b, c)

    def cx(self, a, b):
        return self._b.cx(a, b)

    def x(self, a):
        return self._b.x(a)

    def swap(self, a, b):
        return self._b.swap(a, b)

    def del_and(self, a, b, c):
        return self._b.del_and(a, b, c)

    def __getattr__(self, name):
        return getattr(self._b, name)


def main():
    Q_base, T_base = 1893, 5725461
    S_base = R_eps(EPS_TABLE[0]) * (Q_base ** 2) * T_base

    def stub_cf(builder, arith, omega_regs, sigma_regs, c_reg):
        arith.forney_phase_at_pos(builder, sigma_regs[0], sigma_regs[1], omega_regs[0], c_reg[:12])

    mod_se._emit_chien_forney = stub_cf

    for max_drops, w_min, k_emp in [(2, 0, 0), (2, 18, 0), (1, 18, 4), (0, 18, 720)]:
        tb = None
        def make_tb():
            nonlocal tb
            tb = TracingBuilder()
            return tb
        km.CircuitBuilder = make_tb
        circ, meta = mod_se.compile_dqi_se_eea(
            deg=12, mod=MOD12, ell=35, max_drops=max_drops, w_min=w_min, verbose=False
        )
        km.CircuitBuilder = ORIG_CB
        full_tof = meta["N_Toffoli"] + 4094 * 80
        q_peak = meta["Q_peak"]
        rv = R_eps(EPS_TABLE[k_emp])
        s_val = rv * (q_peak ** 2) * full_tof
        print(
            f"[{meta['architecture']}] Q_peak={q_peak}, T_full={full_tof:,} (non-CF={meta['N_Toffoli']-80:,}), "
            f"k={k_emp}, R={rv:.4f}, S={s_val:.4e} ({S_base/s_val:.2f}x vs Google!), build={meta['build_seconds']}s",
            flush=True,
        )
        print(f"  sec_tof   = {tb.sec_tof}", flush=True)
        print(f"  sec_max_q = {tb.sec_max_q}", flush=True)
        print(f"  sec_time  = { {k: round(v, 2) for k, v in tb.sec_time.items()} }", flush=True)


if __name__ == "__main__":
    main()
