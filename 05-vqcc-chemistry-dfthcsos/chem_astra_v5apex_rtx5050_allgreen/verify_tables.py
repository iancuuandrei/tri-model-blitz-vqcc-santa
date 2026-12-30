# SPDX-License-Identifier: Apache-2.0
"""Independent row reduction, fan-map decoding and hard-constraint replay."""
import csv, json, hashlib, sys, os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from schedule import plant_sign_gauge
HERE=Path(__file__).resolve().parent

def rank(items):
    # This implementation eliminates truth rows, unlike the producer which
    # packs full truth columns. All arithmetic is XOR.
    basis={}
    for x in map(int,items):
        while x:
            pivot=x&-x
            if pivot not in basis:
                basis[pivot]=x
                break
            x^=basis[pivot]
    return len(basis)

def physical(q):
    words=q.reshape(len(q),15,5).astype(np.int64)
    x=words@(1<<(7*np.arange(5)))
    return x^np.c_[np.zeros(len(x),dtype=np.int64),x[:,:-1]]

def ranks(q,bank):
    y=physical(q)
    addr=np.arange(len(y))
    delta=y^y[addr-addr%bank]^y[addr%bank]^y[:1]
    return [rank(col) for col in delta.T]

def check_file(path):
    def read(ext):return json.loads(path.with_suffix(ext).read_text())
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    info=read('.cost.json')
    audit=read('.official.json')
    sched=read('.schedule.json')
    assert info['sha256']==sha==audit['archive_sha256']==sched['sha256']
    assert audit['gate'] and audit['canonical'] and not audit['process']['torch_imported']
    assert sched['total']==sum(b['ccx'] for b in sched['batches'])==info['ccx_3plus8']
    assert [b['k'] for b in sched['batches']]==list(range(15))
    for b in sched['batches']:
        assert b['peak_width']<=128 and b['truth_replayed'] and b['phase_witnesses_replayed']
        assert b['ccx']==b['W']+b['lo']+b['hi']
    with np.load(path,allow_pickle=False) as archive:
        q=archive['angle_words'];tree=archive['tree_edges'];r,b,c=archive['W'].shape
    assert len(q)==76+r*b<=1473 and np.all(q>>6==(q>>5)&1)
    addr=np.arange(len(q))
    after,_=plant_sign_gauge(q,tree,5,sched['gauge'])
    fans=read('.fans.json')
    x=(q.reshape(len(q),15,5).astype(np.int64)&63)@(1<<(6*np.arange(5)))
    for m in (8,16):
        assert info['m'+str(m)]==ranks(q,m)
        assert info['planted_m'+str(m)]==ranks(after,m)
        prev=np.zeros(len(q),dtype=np.int64)
        for k,row in enumerate(fans[str(m)]):
            assert k==row['k'] and row['m']==len(row['kept'])==info['m'+str(m)][k]
            d=prev^x[:,k]
            retained=((d[:,None]>>np.array(row['kept']))&1)@(1<<np.arange(row['m']))
            pred=np.asarray(row['G'])[addr//m]^np.asarray(row['L'])[addr%m]
            for j,mask in enumerate(row['fan']):
                parity=np.bitwise_count(retained&mask).astype(np.int64)&1
                pred^=parity<<j
            assert np.array_equal(prev^pred,x[:,k]) and np.array_equal(x[:,k]^pred,prev)
            prev=x[:,k]
    active=[k for k in range(1,15) if info['m16'][k]<=24]
    assert active==info['followers']==info['surviving_followers']
    if active:
        meta=read('.constraints.json')
        assert meta['sha256']==sha and meta['bank_size']==16
        order=np.asarray(meta['order'])
        assert np.array_equal(np.sort(order),addr)
        assert np.all(order[:76]<76) and np.array_equal((order[76:]-76)//b,(addr[76:]-76)//b)
        assert sorted(p['batch'] for p in meta['plans'])==active
        for p in meta['plans']:
            k=p['batch'];masks=np.asarray(p['P'],dtype=np.int64)
            assert p['idx']==list(range(5*k-5,5*k+5))
            assert np.array_equal(masks[:5],masks[5:]) and rank(masks[:5].flat)==p['k']==30-info['m16'][k]
            right=np.asarray(p['G'])[addr//16]^np.asarray(p['L'])[addr%16]
            assert np.array_equal(right,p['labels'])
            for grid in (q,after):
                dx=grid[:,5*k:5*k+5]^grid[:,5*k-5:5*k]
                left=np.bitwise_xor.reduce(((dx[:,:,None]>>np.arange(6))&1)*masks[None,:5],axis=(1,2))
                assert np.array_equal(left,right)
    print(path.name,'verified',len(q)*15*2,'bidirectional transitions per layout, followers',active)

if __name__=='__main__':
    rows=list(csv.DictReader((HERE/'releases.csv').open()))
    files=sorted(HERE.glob('submission_*.npz'))
    assert {p.name for p in files}=={r['archive'] for r in rows}
    for path in files:check_file(path)
    assert 'torch' not in sys.modules

