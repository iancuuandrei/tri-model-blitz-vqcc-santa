"""Numerics, reversible logic, input validation, and all stored binaries."""
import json
from pathlib import Path
import numpy as np
import pytest
import kickmix as km
from model import (N, ETA, E_UPPER, I, D, Factors, fixture, pack, unpack, shift,
                   load, dense_to_pairs, spectrum, evaluate)
from optimizer import (balanced_tree, check_tree, decode, encode, truncate, rotate_copies,
                       local_tree, quantize)
from qrom import interpolate, evaluate_lut, compile_anf, plan, fold_batches
from verify import inspect, replay, recover_vectors, verify
from cost import prep
from run import comparison

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    return fixture()


def test_variational_bound_and_raw_shift(data):
    p,f = data
    # Slater determinant from the same deterministic seed, independently
    # recover its basis via the known construction rather than diagonalizing h1.
    rng = np.random.default_rng(76113)
    for _ in range(15):
        rng.permutation(np.arange(64) % 8)
    rng.random((15,64))
    rng.normal(size=(15,64,N))
    rng.normal(size=(15,32,64))
    for _ in range(15):
        rng.choice(64,5,replace=False)
        rng.normal(size=(32,32))
    basis = np.linalg.qr(rng.normal(size=(N,N)))[0]
    occ = ETA//2
    P, Q = [basis[:,:k] @ basis[:,:k].T for k in (occ,occ+1)]
    # For single-spin occupation P, Var(X) = tr(P X (I-P) X).
    X = unpack(f.matrices())
    mean = np.einsum("kpq,pq->k",X,P+Q)
    variance = sum(np.sum((Y @ X @ (I-Y))**2) for Y in (P,Q))
    e = np.sum(p.h1*(P+Q)) + .5*(mean@mean+variance) - ETA/2*np.sum(p.S0*(P+Q))
    assert e == pytest.approx(E_UPPER,abs=1e-8)
    assert np.linalg.norm(p.target - f.matrices().T@f.matrices()) < 2e-12
    assert np.linalg.norm(p.h2-p.target) > 0


def test_symmetric_basis_and_weighted_error():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(3,N,N))
    x += x.transpose(0,2,1)
    assert np.allclose(x,unpack(pack(x)))
    assert np.linalg.norm(pack(x)) == pytest.approx(np.linalg.norm(x))
    # Exercise the actual dense (pq),(rs) loader without storing a second dense copy.
    a = np.broadcast_to(np.array(.01),(N,N,N,N))
    y = pack(np.ones_like(I))
    assert np.allclose(dense_to_pairs(a),.01*np.outer(y,y))
    assert np.allclose(shift(I),np.outer(pack(I),pack(I)))


@pytest.mark.parametrize("ext",["npz","h5"])
def test_io_dropin(tmp_path,data,ext):
    p,f = data
    args = dict(h1=p.h1,S0=p.S0,beta1_0=p.beta1_0,h2_pairs=p.h2,N=N,eta=ETA,E_upper=E_UPPER)
    dst = tmp_path/("problem."+ext)
    if ext=="npz":
        np.savez(dst,**args)
        names = None
    else:
        import h5py
        names = {k:"ham/"+k for k in args}
        with h5py.File(dst,"w") as stream:
            for k,v in args.items():
                stream.create_dataset(names[k],data=v)
    seed = tmp_path/"seed.npz"
    np.savez(seed,u=f.u,w=f.w,W=f.W)
    got,init = load(dst,seed,names)
    np.testing.assert_array_equal(got.target,p.target)
    assert got.beta1_0 == p.beta1_0
    np.testing.assert_array_equal(init.w,f.w)
    np.savez(tmp_path/"bad.npz",eta=112)
    with pytest.raises(ValueError,match="Unexpected eta"):
        load(tmp_path/"bad.npz")


def test_floors_and_nonfinite(data):
    from dataclasses import replace
    p,f = data
    X = f.matrices()
    _,V,m = spectrum(p,f,X)
    assert m["lambda_eff"] is not None
    with pytest.raises(ValueError,match="Rejected"):
        evaluate(replace(p,core=m["E_gap"]-3.91),f,V)
    low = Factors(f.u, f.w*.01, f.W*.01)
    assert spectrum(p,low,low.matrices())[2]["lambda_eff"] is None
    with pytest.raises(ValueError,match="Nonfinite"):
        replace(p,beta1_0=np.nan)
    with pytest.raises(ValueError,match="unit"):
        Factors(f.u*2,f.w,f.W).validate()


def test_rotation_preserves_both_tensors(data):
    p,f = data
    g = truncate(f,15,64,23)
    h = rotate_copies(g,sweeps=2)
    a,b = g.matrices(),h.matrices()
    assert np.linalg.norm(a.T@a-b.T@b) < 1e-12
    assert np.linalg.norm(p.one(a,g.W)-p.one(b,h.W)) < 1e-12
    s,t = spectrum(p,g,a)[2],spectrum(p,h,b)[2]
    assert s["E_SOS"] == pytest.approx(t["E_SOS"],abs=1e-9)
    assert t["Lambda"] < s["Lambda"]
    # A rejected low-precision attempt must not produce angle tables.
    assert quantize(p,g,local_tree(),7)[0] is None


def test_tree_and_angle_convention():
    assert np.allclose(decode(np.array([[4,4],[12,0]]),[(0,1),(1,2)],4),[[0,0,1],[0,-1,0]])
    with pytest.raises(ValueError):
        check_tree([(1,2),(0,1)],3)
    v = np.random.default_rng(4).normal(size=(37,N))
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    for tree in (local_tree(),balanced_tree(N,True)):
        check_tree(tree)
        tab = encode(v,tree,22)
        np.testing.assert_allclose(decode(tab,tree,22),recover_vectors(tab,tree,22),atol=2e-15)
        assert np.linalg.norm(decode(tab,tree,22)-v,axis=1).max() < 5e-6


def test_high_only_constraint_and_random_partial_interpolation():
    # Address 3 constrains the high branch while address 1 is free.
    # A shared derivative of 1 at that address needs a compensating constant.
    rows = {0:(1,0),2:(1,1),3:(1,0)}
    assert evaluate_lut(interpolate(rows,[1,0]),2,4)[3] == 0
    rng = np.random.default_rng(190)
    for n in range(2,10):
        for _ in range(8):
            masks = rng.integers(1<<14,size=1<<n)
            rows = {a:(int(m),int(m)&int(rng.integers(1<<14))) for a,m in enumerate(masks)}
            terms = interpolate(rows,list(map(int,rng.permutation(n))))
            assert all(y & rows[a][0] == rows[a][1]
                       for a,y in enumerate(evaluate_lut(terms,n,len(rows))))


def test_padding_and_folding():
    tree = balanced_tree(14)
    rng = np.random.default_rng(377)
    words = rng.integers(64,size=(393,13))
    words[:160,0] = 0
    bs,tab = plan(words,tree,6,3,orders=2)
    n = 9
    folded = fold_batches(bs,n,6,3)
    assert any(b.folded for b in folded)
    for family in (bs,folded):
        circuits = [b.compile(n,6,3) for b in family]
        check = replay(circuits,tab,6,3,774,shots=8)
        np.testing.assert_array_equal(decode(words,tree,6),decode(check,tree,6))


def test_guardrails():
    with pytest.raises(ValueError,match="128"):
        inspect(km.Circuit('REGISTER r0 "selection"\nREGISTER r1 "word_0"\nX q128'),1,2,1)
    good = compile_anf([], [0],1,2,1)
    for suffix, message in [("Z_POW q0 0.25","Z_POW"),("X q3","Dirty workspace"),
                            ("X q0","Address corruption"),("Z q0","Uncorrected phase"),
                            ("X q1","Incorrect angle")]:
        c = km.Circuit(str(good)+"\n"+suffix)
        with pytest.raises(ValueError,match=message):
            inspect(c,1,2,1)
            replay([c],np.zeros((2,1),dtype=np.int64),2,1,77,shots=2)


def test_prep_formula():
    m = prep(54,10,27,27,15,4,16,16,4)
    assert m['C_out']==310 and m['C_in']==1154
    assert m['W_out']==110 and m['W_in']==313 and m['Q_prep']==103


def test_exported_sets(data):
    p,_ = data
    result = json.loads((ROOT/"results_dfthcsos_astra.json").read_text())
    rows, seen = {}, set()
    for label, recorded in result["runs"].items():
        folder = ROOT/recorded["directory"]
        row = rows[label] = verify(folder,p)
        seen.update(folder.glob("*.kmb"))
        for key in ["T_pass","max_Q_oracle","factors_sha256","addresses","K"]:
            assert row[key]==recorded[key]
        for x,y in zip(row["batches"],recorded["batches"],strict=True):
            assert all(v==y[k] for k,v in x.items())
        for key in ["eps_1","eps_2","lambda_eff","Lambda","E_gap"]:
            assert row[key] == pytest.approx(recorded[key],abs=2e-10)
        assert row["modeled"]["S"] == pytest.approx(recorded["modeled"]["S"],rel=1e-10)
        assert row["max_Q_oracle"]<=128 and not row["Z_POW"]
        assert row["eps_1"]<=.02 and row["eps_2"]<=.02
    assert seen == set((ROOT/"circuits").glob("*.kmb"))|set((ROOT/"controls").rglob("*.kmb"))
    winner = rows["candidate"]
    assert winner["T_pass"] < rows["fixed_lut"]["T_pass"] < rows["matched_unary"]["T_pass"]
    assert winner["modeled"]["S"] < rows["baseline"]["modeled"]["S"]
    for folder in ("circuits","controls/matched_unary"):
        with np.load(ROOT/folder/"factors.npz") as f:
            if folder=="circuits":
                reference = dict(f)
            else:
                for k,v in f.items():
                    np.testing.assert_array_equal(v,reference[k])
    for key,control in rows.items():
        if key != "candidate":
            assert comparison(control,winner)["S"]["speedup"] == pytest.approx(
                result["comparisons"][key]["S"]["speedup"])
