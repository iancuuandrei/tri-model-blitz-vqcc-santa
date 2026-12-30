# Modified 2026 by V7-APEX contributors.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Archive checks in an independent CPU process and data-dependent trees."""
import heapq
import shutil
from apex import (np, sys, os, subprocess, json, HERE, N, carrier, unit,
                  savejson, digest, decode, angles, words, tensor, unpack, summary)


def hierarchy(u,w,tie):
    """Huffman minimizes summed path length under measured orbital response.
    Balanced cuts use normalized co-occurrence of orbital amplitudes.
    """
    a = carrier(u,w,tie)
    response = np.einsum("ij,ij->i",a,a)
    weight = response@(u*u)
    pool = [(weight[i],i,i) for i in range(N)]
    heapq.heapify(pool)
    for k in range(N,2*N-1):
        m,_,i = heapq.heappop(pool)
        n,_,j = heapq.heappop(pool)
        heapq.heappush(pool,(m+n,k,(i,j)))
    profile = unit((u**2*np.sqrt(response[:,None])).T)
    affinity = profile@profile.T
    def cut(ids):
        if len(ids)==1:
            return int(ids[0])
        mat = affinity[np.ix_(ids,ids)]
        eigen = np.linalg.eigh(np.diag(mat.sum(1))-mat)[1][:,1]
        ids = ids[np.argsort(eigen,kind="stable")]
        middle = len(ids)//2
        return cut(ids[:middle]),cut(ids[middle:])
    def edges(node):
        pairs = []
        def place(x,depth):
            if isinstance(x,int):
                return x
            i,j = sorted([place(y,depth+1) for y in x])
            pairs.append((depth,i,j))
            return i
        assert place(node,0)==0
        return np.asarray([p[1:] for p in sorted(pairs)],dtype="<i8")
    return edges(pool[0][2]),edges(cut(np.arange(N)))


class Checks:
    """A CPU worker loads the checked raw inputs once per trajectory."""
    def __init__(self,log):
        self.log = log
        self.path = log.path/"candidates"
        self.path.mkdir()
        self.process = subprocess.Popen(
            [sys.executable,"-B","-u",str(HERE/"readback.py"),"--stream"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
            env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        self.log("cpu_reader",pid=self.process.pid,parent=os.getpid(),script=digest(HERE/"readback.py"))

    def __enter__(self):
        return self

    def __exit__(self,typ,value,tb):
        self.process.stdin.close()
        if self.process.wait()!=0 and typ is None:
            raise RuntimeError("CPU verification process failed")
        self.process.stdout.close()

    def verify(self,path,local):
        p = self.process
        print(json.dumps(str(path.resolve())),file=p.stdin,flush=True)
        data = p.stdout.readline()
        if not data:
            raise RuntimeError("CPU verification returned no data")
        rec = json.loads(data)
        assert not rec["process"]["torch_imported"] and rec["process"]["pid"]!=os.getpid()
        assert rec["archive_sha256"]==digest(path)
        v = rec["official"]
        diff = {k:abs(v[k]-local[k]) for k in ("Lambda","E_gap","lambda_eff")}
        diff.update({f"e{i}_mHa":abs(v[f"error_{i}"]*1000-local[f"e{i}_mHa"]) for i in (1,2)})
        if max(diff.values())>2.e-7:
            raise ArithmeticError(f"official mismatch {diff}")
        rec["independent_absolute_differences"] = diff
        return rec

    def trial(self,eng,tag,q,w,one=None,o=None):
        raw,tie,edges = eng.raw,eng.tie,eng.edges
        u = decode(q,edges)
        y = tensor(u,w,tie)
        if o is None:
            o,_ = raw.offsets(y,w,steps=400)
        if one is None:
            h = raw.base-unpack(o.ravel()@y)
            one = words(angles(np.linalg.eigh(h)[1].T,edges))
        local,_ = summary(raw,y,w,o,decode(one,edges))
        local["e2_mHa"] = float(1000*np.linalg.norm(y.T@y-raw.M))
        folder = self.path/tag
        folder.mkdir()
        path = folder/"candidate.npz"
        from orientation import frame,plant
        full=frame(np.concatenate([one,q[tie.ravel()]]).astype('u1'),edges,0)[0]
        assert np.all((full>>6)==((full>>5)&1))
        plant(full,edges)
        u=decode(full[N:],edges)
        np.savez(path,brot=np.int64(7),tree_edges=edges.astype("<i8"),
                 angle_words=full,
                 U=u[tie].astype("<f8"),W=w.astype("<f8"),H2_I=(o+w.sum(1)).astype("<f8"),
                 H1_I=np.asarray(raw.fixed["H1_I"],"<f8"),
                 Hsym_lower=np.asarray(raw.fixed["Hsym_lower"],"<f8"))
        rec = self.verify(path,local)
        rec["stage"] = tag
        rec["provisional_one_body"] = bool(tag.startswith(("probe","SHL","relock","pairs","parity")))
        savejson(folder/"dfthc_math.json",rec)
        self.log("cpu_checked",phase=tag,metrics=rec["official"],sha256=rec["archive_sha256"],
                 passes=rec["passes_chemistry"],target=rec["target"])
        return rec

    def promote(self,rec):
        # Only a complete, verified integer table can get the submission name.
        src = self.path/rec["stage"]/rec["archive"]
        assert not rec["provisional_one_body"]
        dst = self.log.path/("submission.npz" if rec["passes_chemistry"] else "candidate.npz")
        assert not dst.exists()
        shutil.copyfile(src,dst)
        assert digest(dst)==rec["archive_sha256"]
        result = dict(rec,archive=dst.name)
        savejson(self.log.path/"dfthc_math.json",result)
        self.log("official",stage=True,folder=self.log.path.name,metrics=rec["official"],
                 sha256=rec["archive_sha256"],passes=rec["passes_chemistry"],target=rec["target"])
        return result

