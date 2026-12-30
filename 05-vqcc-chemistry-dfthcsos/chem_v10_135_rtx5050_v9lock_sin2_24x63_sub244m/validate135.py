# SPDX-License-Identifier: Apache-2.0
"""Provenance, replay and fixed-entry audits. Run serially after the campaign."""
import guard135
from common import *
from project135 import validate,columns,word
from table import gauge
from shared_residue import parity
def read(p):return json.loads(Path(p).read_text())
def sibling(glob):
    a=list(ROOT.parent.glob(glob))
    assert len(a)==1
    return a[0]
def sources():
    e=sibling('chem_v9_113_*')/'colab_v9_sub200m'
    p133=sibling('chem_v10_133_*')
    p136=sibling('chem_v10_136_*')
    p131=sibling('chem_v10_131_*')
    pins={'inputs/24_63_24.npz':e/'checkpoints/24_63_24.npz','inputs/D24_k2.npz':p133/'waves/D24_k2.npz','snap132.py':sibling('chem_v10_132_*')/'snap132.py','trees/T_phys_spectral_bal.npy':sibling('chem_v10_126_*')/'handoff_a100/T_phys_spectral_bal.npy','tensor_rank_gf2.dll':p131/'tensor_rank_gf2.dll'}
    for t0 in ['24_63_22','26_63_20']:pins['inputs/'+t0+'.npz']=ROOT.parent/'chem_v10_a100_overnight/a100_continuous_seeds'/t0/'continuous.npz'
    for k in ['kernels.py','env.ps1','joint1.py','gauge.py']:pins[k]=p133/k
    for k in ['engine47_v10.py','t_hyperplane.py','guard136.py','verify136.py']:pins[k]=p136/k
    for k in ['v9_lock.py','lm_engine.py','native.py','joint_tree_1body.py','schur_fast.py','chemistry.py','lambda_floor_polish.py','orientation.py','onebody_residue.py','discrete.py','coupled.py','followers.py','follow100.py','recover.py','raw_check.py','context.npz','M.npy','moves.dll','trellis96.dll','inputs.json','raw_replay.json']:
        pins[k]=e/k
    pins['inputs/reference136.json']=p136/'l15_price_table_results.json'
    out=[]
    for k,v in pins.items():
        local=sha(k)
        out.append(dict(file=k,source=str(v),sha256=local,upstream_matches=sha(v)==local))
    for k in ['stream38_cczif.py','stream47_cczif.py','mega_compile.py','gl11_shears.py']:
        out.append(dict(source=str(p131/k),sha256=sha(p131/k)))
    if (p136/'v10_mega_compile.py').exists():out.append(dict(source=str(p136/'v10_mega_compile.py'),sha256=sha(p136/'v10_mega_compile.py'),checked_only=True))
    save('receipts/inputs135.json',out)
def validate_all():
    statuses={}
    for path in sorted(Path('exports').glob('*.npz')):
        stem=path.stem
        d=read('receipts/'+stem+'.raw.json')
        assert d['sha256']==sha(path)
        m=d['metrics']
        assert d['chemistry_pass']==bool(m['gap_in_domain'] and m['Lambda']>49 and m['E_gap']>3.914898 and max(m['error_1'],m['error_2'])<=.02)
        with np.load(path) as z:q,e=z['angle_words'],z['tree_edges']
        assert not parity(q).any() and np.array_equal(q,gauge(q,e))
        layout={12:[12,12],14:[12,12]} if stem.startswith('D24_k2') else {}
        note=None
        for match in Path('receipts').glob('*.fit.json'):
            if stem.startswith(match.name[:-9]):
                doc=read(match)
                if 'layout' in doc:
                    events=[v for v in doc['events'] if v.get('file')==path.name]
                    if events:
                        note=events[0]
                        layout={int(k):v for k,v in doc['layout'].items()}
                        assert note['sha256']==d['sha256']
                        for key in ['e1_mHa','e2_mHa']:
                            assert abs(note['metrics'][key]-d[key])<1e-6
                        if '_mix' in stem:
                            with np.load('exports/'+doc['source']+'.npz') as prev:
                                fixed=columns([j for j in layout if layout[j][1]==12])
                                assert np.array_equal(q[:,fixed],prev['angle_words'][:,fixed])
                        break
        if not stem.endswith(('_base','_presnap','_bestbase')):assert note,stem
        ranks=validate(q,layout)
        assert ranks==d['ranks']
        if stem.startswith('D24_k2'):
            with np.load('inputs/D24_k2.npz') as src:
                assert np.array_equal(q[:,55:],word(src['x'][:,55:].astype(int)))
            for snapshot in Path('runs').glob('D24_k2*.npz'):
                with np.load(snapshot) as s:
                    assert not s['active'][:,55:].any()
                    assert np.array_equal(s['theta'][:,55:],((q[76:,55:].astype(int)+64)%128-64)*(np.pi/64))
        cost_file=Path('receipts')/(stem+'.cost.json')
        if cost_file.exists():
            cost=read(cost_file)
            assert cost['file_sha']==sha(path)
            assert cost['pass_ccx']==sum(z['ccx'] for z in cost['loaders'])
            assert len(cost['loaders'])==15
            for j,row in enumerate(cost['loaders']):
                nxt=q[:,j*5:j*5+5]
                prev=q[:,j*5-5:j*5] if j else np.zeros_like(nxt)
                h=hashlib.sha256(prev.tobytes()+nxt.tobytes()).hexdigest()
                assert row['endpoint_hash']==h and row['qubits']<=128
                assert sha('pricing/'+h+'.kmb')==row['sha256']
        statuses[stem]=dict(layout=layout,rank=ranks,columns_constrained=int(columns(layout).sum()),raw_pass=d['chemistry_pass'],priced=cost_file.exists())
    save('receipts/audit135.json',dict(tables=statuses,rss_peak=peak()))
    print('Validated',len(statuses),'tables',sum(v['raw_pass'] for v in statuses.values()),'passes.',peak())
if __name__=='__main__':
    sources()
    validate_all()



