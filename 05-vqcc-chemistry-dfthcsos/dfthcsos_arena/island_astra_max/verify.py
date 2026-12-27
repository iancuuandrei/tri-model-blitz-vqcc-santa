"""Round-trip both encodings and replay every address with kickmix, then reconstruct tensors."""
from pathlib import Path
import hashlib
import numpy as np
import kickmix as km
from model import N, Factors, evaluate
from optimizer import check_tree
from cost import estimate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(directory, plan, q, beta, j, tree):
    batches, words = plan
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    n = (len(words)-1).bit_length()
    if any(directory.glob("*.kmb")):
        raise FileExistsError(f"Refusing to overwrite an existing circuit set in {directory}")
    np.savez(directory/"factors.npz", w=q.w, W=q.W, beta=beta, J=j, angles=words,
             tree=np.asarray(tree, dtype=np.int64))
    details = []
    for k,b in enumerate(batches):
        c = b.compile(n,beta,j)
        filename = directory / f"Angles_{k:02}"
        c.to_file(filename.with_suffix(".kmb"), format="kmb")
        c.to_file(filename.with_suffix(".kmx"), format="kmx")
        details.append(dict(required_addresses=b.forced_rows,
                            method="unary" if b.terms is None else "fold" if b.folded else "anf",
                            correction_rank=b.folded.rank if b.folded else 0,
                            folded_bit=b.folded.bit if b.folded else None))
    return details


def inspect(c, n, beta, j):
    regs = c.register_data
    widths = {"selection":n} | {f"word_{i}":beta for i in range(j)}
    if set(regs) != set(widths) or c.num_registers != len(widths):
        raise ValueError("Unexpected register names")
    if c.num_qubits > 128:
        raise ValueError("Oracle exceeds 128 qubits")
    index = 0
    for name, width in widths.items():
        if list(regs[name]) != [km.q(i) for i in range(index,index+width)]:
            raise ValueError("Malformed or overlapping register")
        index += width
    stats = c.operation_statistics()
    if stats.get('Z_POW',0):
        raise ValueError("Forbidden Z_POW")
    return dict(Q=c.num_qubits, W_ang=c.num_qubits-index, T=stats.num_toffoli_like,
                Z_POW=0, ops=dict(stats.items()))


def bit_planes(words, beta):
    return ((words[:, :, None] >> np.arange(beta)) & 1).astype(bool).reshape(len(words),-1).T.copy()


def integers(planes, beta):
    return planes.T.reshape(planes.shape[1],-1,beta).astype(np.int64) @ (1 << np.arange(beta))


def replay(circuits, words, beta, j, seed, shots=64, chunk=128):
    """Use one simulator across the entire forward and reverse stream for each block."""
    size, edges = words.shape
    n = (size-1).bit_length()
    kmax = len(circuits)
    padded = np.pad(words, ((0,0),(0,(-edges)%j)))
    if padded.shape[1] != kmax*j or shots < 1:
        raise ValueError("Wrong number of oracles or shots")
    if words.dtype.kind not in 'iu' or np.any((words<0)|(words >= 1 << beta)):
        raise ValueError("Invalid expected angle words")
    address = [km.q(i) for i in range(n)]
    outputs = [km.q(i) for i in range(n,n+j*beta)]
    workspace = [km.q(i) for i in range(n+j*beta,max(c.num_qubits for c in circuits))]
    recovered = np.empty_like(padded)
    rng = np.random.default_rng(seed & ((1<<64)-1))
    for start in range(0,size,chunk):
        end = min(start+chunk, size)
        a = np.arange(start,end)
        plane = bit_planes(a[:,None], n)
        target = padded[start:end].reshape(len(a),kmax,j)

        def check(sim,selection,tag):
            if sim.read_phase_flipped_across_shots(out=int):
                raise ValueError(f"Uncorrected phase in {tag}")
            if not np.array_equal(selection,sim.read_across_shots(address)):
                raise ValueError(f"Address corruption in {tag}")
            if workspace and any(sim.read_across_shots(workspace,out=int)):
                raise ValueError(f"Dirty workspace in {tag}")

        sim = km.Simulator(batch_size=len(a)*shots, seed=(seed+start)%(1<<256))
        selection = np.repeat(plane,shots,axis=1)
        sim.write_across_shots(address,selection)
        zero = np.zeros((len(a),j), np.int64)
        for forward in (True,False):
            for k in (range(kmax) if forward else reversed(range(kmax))):
                sim.do(circuits[k])
                tag = (start,k,forward)
                check(sim,selection,tag)
                got = sim.read_across_shots(outputs).reshape(beta*j,len(a),shots)
                if np.any(got != got[:,:,:1]):
                    raise ValueError(f"Nondeterministic output in {tag}")
                decoded = integers(got[:,:,0], beta)
                expected = target[:,k] if forward else target[:,k-1] if k else zero
                if not np.array_equal(decoded,expected):
                    raise ValueError(f"Incorrect angle in {tag}")
                if forward:
                    recovered[start:end,k*j:(k+1)*j] = decoded
        # Additional independent XOR check, one pseudorandom initial word per address.
        dirty = km.Simulator(batch_size=len(a), seed=(seed ^ (1<<252) ^ start))
        dirty.write_across_shots(address,plane)
        for k,c in enumerate(circuits):
            before = rng.integers(1<<beta,size=(len(a),j),dtype=np.int64)
            dirty.write_across_shots(outputs,bit_planes(before,beta))
            dirty.do(c)
            check(dirty,plane,("random",start,k))
            delta = target[:,k] ^ (target[:,k-1] if k else zero)
            if not np.array_equal(integers(dirty.read_across_shots(outputs),beta),before^delta):
                raise ValueError("XOR on nonzero words failed")
    if np.any(recovered[:,edges:]):
        raise ValueError("Padding was not zero")
    return recovered[:,:edges]


def recover_vectors(words, tree, beta):
    """Independent literal planar recurrence (Eq. 66) without encoder zero-snapping."""
    check_tree(tree)
    out = np.zeros((len(words), N))
    out[:, 0] = 1.
    for i,(p,q) in enumerate(tree):
        theta = np.pi * words[:,i] / (1 << (beta-1))
        a,b = out[:,p].copy(),out[:,q].copy()
        co,si = np.cos(theta),np.sin(theta)
        out[:,p],out[:,q] = co*a-si*b,si*a+co*b
    return out


def verify(directory, problem, shots=64):
    directory = Path(directory)
    with np.load(directory/"factors.npz", allow_pickle=False) as f:
        words,w,W,tree = f["angles"],f["w"],f["W"],f["tree"].tolist()
        beta,j = f["beta"].item(),f["J"].item()
    r,c,b = w.shape
    if words.shape != (N+r*b,N-1) or not (1 <= j < N and 2 <= beta <= 60):
        raise ValueError("Wrong shape, precision, or batch size")
    n = (len(words)-1).bit_length()
    check_tree(tree)
    paths = [directory/f"Angles_{k:02}.kmb" for k in range((N-2+j)//j)]
    if set(directory.glob("*.kmb")) != set(paths) or set(directory.glob("*.kmx")) != {
            p.with_suffix('.kmx') for p in paths}:
        raise ValueError("Unexpected or missing oracle files")
    circuits, data = [], []
    for path in paths:
        ckt = km.Circuit.from_file(path,format='kmb')
        if ckt != km.Circuit.from_file(path.with_suffix(".kmx"),format="kmx"):
            raise ValueError("Text/binary mismatch")
        data.append(dict(name=path.name, sha256=digest(path),**inspect(ckt,n,beta,j)))
        circuits.append(ckt)
    seed = int(hashlib.sha256(b''.join(bytes.fromhex(d["sha256"]) for d in data)).hexdigest(),16)
    got = replay(circuits,words,beta,j,seed,shots)
    vectors = recover_vectors(got,tree,beta)
    f = Factors(vectors[N:].reshape(r,b,N),w,W)
    m = evaluate(problem,f,vectors[:N])
    total = sum(d["T"] for d in data)
    largest = max(d["Q"] for d in data)
    anc = max(d["W_ang"] for d in data)
    modeled = estimate(f.ranks,beta,j,total,anc,m["lambda_eff"])
    return dict(R=r,B=b,C=c,beta=beta,J=j,K=len(data),addresses=len(words),
                selection_width=n,shots_per_address_per_direction=shots,
                random_xor_shots_per_address=1,stream_oracle_shots=2*len(words)*shots*len(data),
                angles_recovered=got.size,angle_bit_errors=0,phase_errors=0,workspace_errors=0,
                address_errors=0,Z_POW=0,max_Q_oracle=largest,max_W_ang=anc,
                T_pass=total,T_angles=2*total,angle_TQ=2*total*largest,
                **m,modeled=modeled,batches=data,factors_sha256=digest(directory/"factors.npz"))
