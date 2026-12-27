import gzip
import json
import math
from pathlib import Path
import struct
import numpy as np
import pytest

from engine import Circuit, DirtyWire, Simulator, unpack
from engine.arithmetic import add, normalize, product
from engine.lookup import erase, select
from engine.kmb import encode, text_format
from engine.native import LIB, Replay
from invsqrt import Spec, Plan, baseline, compile_circuit, fixed, ticks, normalized
from search import V2, V3, predict, samples


def read(c, wires):
    return sum(unpack(c.check.q[t], c.check.size).astype(np.uint64) << i
               for i, t in enumerate(wires))


def test_reject_dirty_free_immediately():
    c = Circuit(3)
    anc, = c.allocate()
    c.emit("CNOT", 0, anc)
    with pytest.raises(DirtyWire, match="dirty free"):
        c.free([anc])
    c.emit("CX", 0, anc)
    c.free([anc])
    assert c.allocate() == [anc]
    c.emit("AND", 0, 1, anc)
    with pytest.raises(DirtyWire, match="AND_DAG"):
        c.emit("AND_DAG", 1, 2, anc)
    with pytest.raises(DirtyWire, match="clean target"):
        c.emit("AND", 0, 1, anc)
    c.emit("AND_DAG", 0, 1, anc)
    c.free([anc])
    assert c.counts()["N_Toffoli"] == 1
    assert c.counts()["Q_peak"] == 4


def test_primitives_and_global_phase():
    c = Circuit(3)
    c.emit("T", 0)
    c.emit("Tdg", 1)
    c.rz(2, math.pi/4)
    c.phase_turns(1, -3, 5)
    x = np.arange(8)
    expected = ((x & 1)*4 - ((x>>1)&1)*7 + ((x>>2)&1)*4 - 2) % 32
    assert np.array_equal(c.check.finish(), expected.astype(np.uint64) << 59)
    assert c.counts()["N_T"] == 3
    assert c.counts()["N_Toffoli"] == (4-2) + (5-2)
    if LIB.exists():
        assert np.array_equal(Replay(3, c.gates)(x), c.check.finish())
    with pytest.raises(ValueError):
        c.emit("RZ", 2, 1)
    with pytest.raises(ValueError):
        c.emit("CCX", 0, 0, 1)


def test_kmb_quarter_and_finest_dyadic():
    c = Circuit(5)
    c.phase_gradient_add(c.x)
    assert c.counts()["N_Toffoli"] == 3
    assert c.counts()["Q_peak"] == 13
    binary, stats = encode(c)
    assert stats["fine_rotations"] == 2 and stats["exact_T_angles"] == 1
    assert list(text_format(c))[-5:] == [
        "Z_POW q0 0.0625", "Z_POW q1 0.125", "Z_POW q2 0.25",
        "Z_POW q3 0.5", "Z_POW q4 1.0"]
    assert struct.unpack_from("<4I", binary, 16) == (2, 5, 0, 1)
    assert binary[-104:-24] == b"".join(struct.pack("<QQ", 0, 1 << (59+j)) for j in range(5))


@pytest.mark.parametrize("a,b", [(1, 1), (2, 6), (4, 4), (5, 6)])
def test_add_all_inputs(a,b):
    c = Circuit(a+b)
    x = np.arange(1 << (a+b), dtype=np.uint64)
    add(c, c.x[:a], c.x[a:])
    assert np.array_equal(read(c,c.x[a:]), ((x >> a) + (x & ((1 << a)-1))) % (1 << b))
    assert np.array_equal(read(c,c.x[:a]), x & ((1 << a)-1))
    c.undo(c.gates[:])
    assert c.counts()["N_Toffoli"] == 2*(b-1)


@pytest.mark.parametrize("drop", range(6))
def test_truncated_product_all_inputs(drop):
    c = Circuit(9)
    x = np.arange(512, dtype=np.uint64)
    out = product(c, c.x[:4], c.x[4:], drop)
    exact = sum((((x>>i)&1)*((x>>(j+4))&1)) << (i+j-drop)
                for i in range(4) for j in range(5) if i+j >= drop)
    assert np.array_equal(read(c,out), exact)
    c.undo(c.gates[:])
    c.check.finish()


@pytest.mark.parametrize("compact", [False, True])
def test_normalization(compact):
    s = Spec(5)
    c = Circuit(s.width)
    normalize(c, compact)
    m, _ = normalized(np.arange(1 << s.width), s)
    assert np.array_equal(read(c, c.x), m)
    c.undo(c.gates[:])
    c.check.finish()


@pytest.mark.parametrize("lam", [1, 2, 4, 8, 16])
def test_selectswap(lam):
    c = Circuit(5)
    data = [0]*8 + list(range(8,32))
    lanes = [c.allocate(5) for _ in range(lam)]
    select(c,c.x,data,lanes)
    assert np.array_equal(read(c,lanes[0]), data)
    if lam == 1:
        erase(c,c.x,data,lanes[0])
        modified = c.gates[:]
        modified.pop(next(i for i,g in enumerate(modified) if g[0]=="CZ_IF"))
        with pytest.raises(DirtyWire, match="uncancelled"):
            Simulator(5,np.arange(32)).run(modified)
        if LIB.exists():
            with pytest.raises(DirtyWire):
                Replay(5,modified)(np.arange(32))
    else:
        c.undo(c.gates[:])
    c.check.finish()


@pytest.mark.parametrize("p",[
    baseline(Spec(6)), Plan(V2, 0, 8, 25, 4, 0), Plan(V2, 1, 9, 28, 2, 2),
    Plan(V2, 2, 7, 27, 4, 1), Plan(V3, 2, 9, 27, 1, 2, False, True),
    Plan(V3, 2, 9, 27, 1, 2, True, True), Plan(V3, 2, 8, 26, 1, 4, True, False)])
def test_compile_replay_count(p):
    s = Spec(6)
    x = np.arange(s.maximum+1, dtype=np.uint64)
    c = compile_circuit(s, p, probes=x)
    truth = ticks(s,p,x)
    assert np.array_equal(c.check.finish(),truth)
    if not p.newton:
        for field,value in predict(s,p).items():
            assert c.counts()[field] == value
    if LIB.exists():
        assert np.array_equal(Replay(s.width,c.gates)(x),truth)


def test_alternate_precision():
    s = Spec(n_p=7, epsilon=2.**-17)
    p = Plan(V3, 2, 7, 22, guard=3, measure=True)
    x = np.arange(1,s.maximum+1,dtype=np.uint64)
    c = compile_circuit(s,p,probes=x)
    assert np.array_equal(c.check.finish(), ticks(s,p,x))
    assert np.max(abs(fixed(s,p,x)*np.sqrt(x)/2**(p.b+s.n_p)-1)) < s.epsilon


@pytest.mark.parametrize("n", [10, 16])
def test_published_winner(n):
    s=Spec(n)
    path=Path(__file__).parent / f"gates/np{n}/v3_pebble_uncompute.json.gz"
    if not path.exists():
        pytest.skip("regenerate via run.py")
    raw=json.loads(gzip.decompress(path.read_bytes()))
    p=Plan(**raw["plan"])
    x=samples(s,4096)
    z=Simulator(s.width,x).run(raw["gates"])
    assert np.array_equal(z,ticks(s,p,x))
    assert np.max(abs(fixed(s,p,x)*np.sqrt(x)/2**(p.b+s.n_p)-1)) < s.epsilon


def test_all_published_artifacts_and_receipts():
    import hashlib
    root = Path(__file__).parent
    if not (root/"qualtran_checks.json").exists():
        pytest.skip("optional crosscheck.py receipts")
    data = json.loads((root/"results_astra.json").read_text())
    checks = {r["stem"]: r for r in json.loads((root/"qualtran_checks.json").read_text())}
    for experiment in data["experiments"]:
        spec = Spec(**experiment["spec"])
        for row in experiment["variants"]:
            stem = row["artifact_stem"]
            verified = checks[stem]
            binary = (root/(stem + ".kmb")).read_bytes()
            ir = (root/(stem + ".json.gz")).read_bytes()
            assert verified["kmb_sha256"] == row["kmb_sha256"] == hashlib.sha256(binary).hexdigest()
            assert row["ir_gzip_sha256"] == hashlib.sha256(ir).hexdigest()
            assert row["clean_uncompute_verified"] and row["output_bits_match"]
            assert row["max_relative_err"] < spec.epsilon
            assert row["checked_positive_inputs"] == experiment["inputs"] == verified["inputs"]
            assert row["C_fusion"] == row["Q_peak"]*(row["N_Toffoli"]+row["N_T"]/4)
            assert all(" PASS " in line for line in verified["batches"])
            count = sum(int(line.split("inputs=")[1].split()[0]) for line in verified["batches"])
            assert count == verified["inputs"]
            if spec.n_p == 10 and row["name"] == V3:
                assert verified["repeats"] == 64 and count == spec.maximum
                c = compile_circuit(spec, Plan(**row["plan"]))
                assert binary == encode(c)[0]
                assert (root/(stem + ".kmx")).read_text().splitlines() == list(text_format(c))
