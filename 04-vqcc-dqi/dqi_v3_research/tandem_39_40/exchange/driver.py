# SPDX-License-Identifier: Apache-2.0
"""Isolated binary exchange experiment. Run via guard.py from tandem_39_40."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import psutil

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE and sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__
assert Path(os.environ["TEMP"]) == Path(os.environ["TMP"]) == HERE
assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(psutil.Process().cpu_affinity()) == 1
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    assert os.environ[key] == "1"
os.environ["TMPDIR"] = str(HERE)
old = HERE.parents[1] / 'dimension_38'
frozen = old / 'results/open18.jsonl'
bank = old / 'common/widebank.txt'
windows = [json.loads(v) for v in frozen.read_text().splitlines()]
parents = {}
for line in bank.read_text().splitlines():
    name, tag, rid, size, *data = line.split()
    assert name == "mul12" and int(size) == 42 and len(data) == 126
    parents[int(rid)] = [list(map(int, data[i:i+3])) for i in range(0,len(data),3)]
for w in windows:
    p = parents[w["parent"]]
    h = hashlib.sha256(b"mul12")
    for term in sorted(p):
        h.update(struct.pack('<QQQ', *term))
    assert h.hexdigest() == w["formula"] and len(w["terms"]) == w["k"]
    assert sum(1 << i for i in w["indices"]) == w["mask"]
    assert [p[i] for i in w["indices"]] == w["terms"]
assert len(windows) == 10

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def bits(u):
    while u:
        lsb = u & -u
        yield lsb.bit_length() - 1
        u ^= lsb

def span(words):
    values = [0]
    for v in words:
        if v not in values:
            values += [x ^ v for x in values]
    return values

def command(argv, body="", timeout=16):
    with tempfile.TemporaryFile(dir=HERE) as inp, tempfile.TemporaryFile(dir=HERE) as out:
        inp.write(body.encode('ascii'))
        inp.seek(0)
        start = time.monotonic()
        peak = 0
        with subprocess.Popen(argv,stdin=inp,stdout=out) as job:
            child = psutil.Process(job.pid)
            while job.poll() is None:
                try:
                    for part in [child,*child.children(recursive=True)]:
                        peak = max(peak,part.memory_info().peak_wset)
                except psutil.NoSuchProcess:
                    pass
                if time.monotonic()-start > timeout:
                    job.kill()
                    raise TimeoutError(argv[0])
                time.sleep(.025)
            assert peak < 400_000_000 and job.returncode == 0, (peak,job.returncode)
        out.seek(0)
        record = dict(program=Path(argv[0]).name, sampled_peak_bytes=peak,
                      wall_s=round(time.monotonic()-start,3))
        print(record,flush=True)
        return out.read().decode().splitlines(), record

def values(terms):
    out = []
    for i in range(12):
        for j in range(12):
            acc = 0
            for x,y,z in terms:
                assert 0 < min(x,y,z) and max(x,y,z) < 4096
                if x>>i & 1 and y>>j & 1:
                    acc ^= z
            out.append(acc)
    return out

def verify(rid, terms):
    win = windows[rid]
    prev = parents[win['parent']]
    body = [a for i,a in enumerate(prev) if i not in win["indices"]] + terms
    assert len(terms) < win['k'] and len(body) <= 41
    assert values(terms) == values(win["terms"])
    assert values(body) == values(prev) == values(parents[0])
    return dict(row=rid, parent=win["parent"], window=terms, body=body,
                body_basis_pairs=144, window_basis_pairs=144)

source = HERE / 'exchange.cpp'
target = HERE / '_exchange.exe'
flags = ['g++','-std=c++20','-O3','-march=native','-Wall','-Wextra','-Werror',
         '-Wl,--no-insert-timestamp',source.name,'-o',target.name]

def experiment(mode, ids):
    text = ""
    for rid in ids:
        w = windows[rid]
        modes = [2,0] if all(a==b for a,b,c in w['terms']) else [2,0,1]
        for z in modes:
            text += f"{rid} {z} {w['k']} " + " ".join(str(c) for t in w['terms'] for c in t) + "\n"
    lines, cost = command([str(target),mode],text,timeout=22)
    result = []
    for line in lines:
        print(line,flush=True)
        if line.startswith("W "):
            _,rw,*vals = line.split()
            assert len(vals)%3 == 0
            result.append(verify(int(rw),[list(map(int,vals[i:i+3])) for i in range(0,len(vals),3)]))
        else:
            result.append({k:int(v) for k,v in (item.split("=") for item in line.split())})
    return dict(mode=mode, windows=ids, cost=cost, outcomes=result)


def fixture_test():
    fixtures = {
        'two':[[13,6,5],[14,10,5],[2,1,6],[5,15,2],[9,7,1],[7,12,3]],
        'three':[[1,9,1],[2,10,4],[12,3,5],[6,13,2],[15,8,5],[13,11,5],[9,7,2]]}
    records=[]
    for mode,P in fixtures.items():
        lines,cost=command([str(target),mode], "100 2 "+str(len(P))+" "+" ".join(str(x) for t in P for x in t)+"\n")
        assert len(lines)==2 and lines[0].startswith("W 100 ") and lines[-1].endswith("won=1")
        vals = list(map(int,lines[0].split()[2:]))
        w = [vals[i:i+3] for i in range(0,len(vals),3)]
        assert len(w)<len(P) and values(P)==values(w)
        def pair_rank(terms):
            A={}
            for x,y,z in terms:
                u=sum(y << (12*i) for i in bits(x))
                while u and u.bit_length() in A: u ^= A[u.bit_length()]
                if u:A[u.bit_length()]=u
            return len(A)
        record=dict(mode=mode, seed=P, witness=w, quotient_rank=pair_rank(P+w)-pair_rank(P),
                    basis_pairs=144, log=lines[1], cost=cost)
        assert record["quotient_rank"]==dict(two=2,three=3)[mode]
        print(record,flush=True)
        records.append(record)
    Path("fixtures.json").write_text(json.dumps(records,indent=2)+"\n",newline="\n")

def rank(words):
    rows={}
    for u in words:
        while u and u.bit_length() in rows:
            u ^= rows[u.bit_length()]
        if u: rows[u.bit_length()]=u
    return len(rows)

def projection_checks(info):
    body = windows[info["row"]]["terms"]
    all_mask = (1<<len(body))-1
    z = info["z"]
    checked = []
    for field,held,n in [("block","kill",9),("small","smallkill",8)]:
        B = info[field]
        if not B:continue
        L = info[held]
        R = all_mask ^ B ^ L
        assert B.bit_count()==n and not B&L and not R&(B|L)
        for j,F in [((z+1)%3,L),((z+2)%3,R)]:
            def coords(C):
                return set(span([body[i][j] for i in bits(C)]))
            assert coords(B) & coords(F) == {0}
        entries = [body[i] for i in bits(B)]
        ranks=[]
        for j in range(3):
            values = [t[j] for t in entries]
            assert rank(values)==4
            rows = span([sum((v>>b&1)<<i for i,v in enumerate(values)) for b in range(12)])
            def contraction(v):
                mat=[0]*12
                for i in bits(v):
                    for a in bits(entries[i][(j+1)%3]):
                        mat[a]^=entries[i][(j+2)%3]
                return rank(mat)
            census=sorted(contraction(v) for v in rows if v)
            assert census == ([4]*15 if n==9 else [3]*5+[4]*10)
            ranks.append(census)
        checked.append(dict(size=n,block=B,left=L,right=R,ranks=ranks))
    return checked

def summarize():
    groups = dict(one=[(0,9)],two=[(0,9)],three=[(0,1),(2,3),(4,6),(7,9)],
                  sparse=[(i,i) for i in range(8)]+[(8,9)])
    keys = [(i,z) for i in range(10) for z in ([2,0,1] if i==7 else [2,0])]
    summary={}
    raw={}
    checks=[]
    for mode,chunks in groups.items():
        rows={}
        for lo,hi in chunks:
            filename=f"{mode}_{lo}_{hi}.json"
            doc=json.loads(Path(filename).read_text())
            assert doc['mode']==mode and doc['windows']==list(range(lo,hi+1))
            for field,path in [('source',source),('windows',frozen),('bank',bank),('binary',target)]:
                assert doc[field+'_sha256']==sha(path)
            assert doc['cost']['sampled_peak_bytes']<400_000_000
            for rec in doc['outcomes']:
                key=(rec['row'],rec['z'])
                assert rec['won']==0 and key not in rows and rec['extra_atoms']==0
                assert rec['h']==dict(one=1,two=2,three=3,sparse=3)[mode]
                if mode=='one':
                    checks.append(dict(row=key[0],z=key[1],blocks=projection_checks(rec)))
                else:
                    for col in ('block','kill','small','smallkill','multi','classes','b2','b3','k','xdim','ydim','zdim'):
                        assert rec[col]==raw['one'][key][col]
                rows[key]=rec
        assert list(rows)==keys
        raw[mode]=rows
        summary[mode]={}
        for name,ids in [('first_two',[0,1]),('remaining',list(range(2,10))),('all',list(range(10)))]:
            summary[mode][name]={k:sum(r[k] for (i,z),r in rows.items() if i in ids) for k in [
                'raw','unique','capacity','support','tested','feasible','nodes','scans','joins','r1','r2','r1ok','r2ok']}
        print(mode,summary[mode]['first_two'],summary[mode]['all'])
    print("isolations",len(checks),"independent block checks",sum(len(c["blocks"]) for c in checks))
    table=[]
    for i,z in keys:
        d=raw['one'][i,z]
        table.append(dict(row=i,z=z,parent=windows[i]['parent'],mask=windows[i]['mask'],
                          k=d['k'], m=d['multi'], classes=d['classes'], least2=d['b2'],
                          least3=d['b3'],supports2=d['supports2'],supports3=d['supports3'],
                          by_mode={m:raw[m][i,z]['unique'] for m in raw},
                          total_tests=sum(raw[m][i,z]['tested'] for m in raw)))
    print('first two',table[:4])
    # Independent lower bound for row 8. Every exterior old pair is in
    # the slice span. The projection preserves the rank-nine block.
    info8=raw['one'][8,2]
    B=info8['block']
    z8=[t[2] for t in windows[8]['terms']]
    F=((1<<len(z8))-1)^B
    assert len(z8)==15 and B.bit_count()==9
    assert rank(z8)==rank(z8[i] for i in bits(B))+F.bit_count()==10
    assert rank(sum(t[1]<<(12*i) for i in bits(t[0])) for t in windows[8]["terms"])==15
    direct8=dict(row=8,block=B,exterior=F,exterior_independent=F.bit_count(),rank=15)
    for row in table:
        reference=raw['one'][row['row'],row['z']]
        row['least4']=reference['b4'] if reference['b4']<=row['k'] else None
        assert row['least4'] is None or row['least4']>=11
    for i in range(10):
        items=[o for o in table if o['row']==i]
        print('window',i,'h1 h2 h3a h3b tests b4',*(sum(o['by_mode'][m] for o in items) for m in raw),
              sum(o['total_tests'] for o in items),[o['least4'] for o in items])
    result = dict(direct_rank_8=direct8,VERIFIED_isolated=summary,detail=table,projection_checks=checks,
                  hashes={str(p.name):sha(p) for p in (source,Path(__file__),target,bank,frozen)})
    Path('coverage.json').write_text(json.dumps(result,indent=2)+"\n",newline="\n")

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == 'test':
        fixture_test()
    elif mode == 'summary':
        summarize()
    elif mode == 'build':
        lines, meta = command(flags,timeout=22)
        print("binary",sha(target))
    elif mode == 'clean':
        target.unlink(missing_ok=True)
        for temp in ['res_0_1.json','res_0_2.json','res_2_9.json','three_0_0.json',
                     'three_1_1.json','two_0_1.json','two_2_9.json']:
            (HERE / temp).unlink(missing_ok=True)
    else:
        ids = list(map(int,sys.argv[2:]))
        result = experiment(mode,ids)
        result["source_sha256"] = sha(source)
        result["binary_sha256"] = sha(target)
        result["windows_sha256"] = sha(frozen)
        result["bank_sha256"] = sha(bank)
        (HERE / f"{mode}_{ids[0]}_{ids[-1]}.json").write_text(json.dumps(result,indent=2)+"\n",newline="\n")
