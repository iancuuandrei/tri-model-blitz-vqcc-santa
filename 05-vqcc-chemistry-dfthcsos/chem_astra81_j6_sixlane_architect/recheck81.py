"""Re-read KMB outputs, verify entire chains with the original Python control flow."""
from windows81 import FamilyMember,verifier_modules,SimpleNamespace
from passes81 import *
from costing import pricing
cir,ver=verifier_modules()
def readcsv(f):return list(csv.DictReader(open(f,encoding='utf8',newline='')))
def run(n,j,B):
    dest=Path(f'results/contract_{n}_{j}_{B}.json')
    detail=readcsv(f'results/pass_{n}_{j}_{B}.csv')
    selected=[x for x in detail if x['selected']=='1']
    assert [int(t['k']) for t in selected]==list(range(math.ceil(75/j)))
    cc=0
    for t in selected:
        k=t['k'];alt=[int(r['ccx']) for r in detail if r['k']==k]
        assert len(alt)==3 and min(alt)==int(t['ccx'])
        assert sha(t['trace'])==t['sha256']
        cc+=int(t['ccx'])
    fam=[FamilyMember(t['trace']) for t in selected]
    # One symbolic copy per address, no simulated random choices or salts.
    words,layout,tof=cir.recover_words_from_circuits(fam,num_vectors=n,num_angles=75,shots_per_address=1,seed=81)
    q,G,w=control(n,j) if B=='control' else table(n,j,B)
    assert np.array_equal(words,q.reshape(n,-1)[:,:75])
    assert tof==2*cc and layout.batch_size==j and layout.brot==7
    assert len(layout.selection)==11 and all(t.num_qubits<=128 for t in fam)
    shape=SHAPES[n]
    inp=SimpleNamespace(w=np.empty(shape),num_orbitals=76)
    res=ver.resource_costs(inp,fam,7,tof)
    p=pricing(shape,j,cc)
    assert int(res['qubits'])==p['Q'] and int(res['heuristic_toffoli'])==p['Tnl']
    assert res['angles_within_cap'] and res['angles_persistent_qubits']==7*j
    record=dict(code='unmodified circuits.recover_words_from_circuits and verify.resource_costs',runtime='Windows symbolic adapter, no official Kickmix',A=n,J=j,B=B,ccx=cc,table_hash=hashlib.sha256(words.astype('<i8').tobytes()).hexdigest(),resources=res,peak=rss())
    save(dest,record)
    print(n,j,B,cc,res['qubits'],res['heuristic_toffoli'],rss(),flush=True)
def allcases(ns):
    for n in ns:
        for B in (['control'] if n in [1473,1840] else [])+list(BUDGETS):
            for j in [5,6]:run(n,j,B)
        save('receipts/recheck_'+str(n)+'.json',dict(peak_rss=check()))
if __name__=='__main__':allcases(list(map(int,sys.argv[1:])) or SHAPES)
