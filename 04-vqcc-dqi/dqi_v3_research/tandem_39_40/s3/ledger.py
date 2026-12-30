# SPDX-License-Identifier: Apache-2.0
"""Reconcile both S3 receipts and reprice the non-overlapping changes."""
from pathlib import Path
from collections import Counter
import json,hashlib
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
ROOT = LAB/'source76'
CENSUS = LAB/'meta_flip_37/results/expanded_census.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    columns = read(HERE/'columns.json')
    walk = read(HERE/'walk_joint.json')['VERIFIED_isolated']
    joint = read(HERE/'joint.json')['VERIFIED_isolated']
    singles = read(HERE/'sweep.json')
    for key,h in singles['sha256'].items():
        assert sha(ROOT/key)==h
    rows = columns['VERIFIED_isolated']['rows']
    assert len(rows)==21 and not columns['VERIFIED_isolated']['errors']
    assert sum(x['negative_omit_sign'] for x in joint['layouts'])==616
    assert walk['matched_boundaries'] and walk['identical_masks']
    assert walk['candidate']['scratch_peak']==24 and not walk['candidate']['sign_errors']
    site_counts,products,delta = Counter(), Counter(), Counter()
    for where,k in [('forward','fw'),('reverse','rv')]:
        actual = Counter()
        for x in walk['bindings'][where]:
            name='Q_H' if x['group']=='Q_or_H' else x['group']
            actual[name,x['delta'],x['m']] += x['sites']
        expected = Counter()
        for row in rows:
            name,d,m,n=row['group'],row['d'],row['m'],row[k]
            if not n:
                continue
            expected[name,d,m] += n
            site_counts[name] += n
            delta[k] += n*(row['T0']-row['T1'])
            products['mul24'] -= n*row['rows']
            if name=='triple':
                products['polarized_T'] += n*(row['T1']-(95*m+240 if m>=9 else 0))
                products['mul12'] -= n*(0 if m>=9 else 3*m)
            else:
                products['mul12'] += 2*n
        assert expected==actual
        assert walk['baseline'][k+'_subset']-walk['candidate'][k+'_subset']==delta[k]
    saved = -99*products['mul24']-42*products['mul12']-products['polarized_T']
    assert saved==sum(delta.values())==columns['PROJECTED']['saved_T']==977
    base = read(CENSUS)['VERIFIED']['separate_after_jet']
    separate = {k:base[k]+products[k] for k in ('mul12','mul24')}
    full = read(ROOT/'expected.json')['variants']['Full']
    assert full['raw_T']-full['saved']==full['static_T']==325796 and full['Q']==889
    checks = [ROOT/'expected.json', CENSUS, ROOT/'CHANGES76.md', ROOT/'converter.py',
              ROOT/'fused_cell.py', ROOT/'jet_macros.py', ROOT/'transitions63.py',
              ROOT/'stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py',
              ROOT/'stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_pairwalk.py',
              *(ROOT/k for k in singles['sha256']), *sorted(HERE.glob('*.py')),
              *(HERE/k for k in ('columns.json','walk_joint.json','sweep.json','joint.json'))]
    out = {'VERIFIED_isolated':dict(groups=site_counts,gate_difference=delta,repricing=products,
                                     matched_model_HMR=walk['candidate']['hmr_bits'],
                                     model_shots=walk['shots'],data_and_sign_errors=0),
           'PROJECTED':dict(**columns['PROJECTED'],separate_after_jet=separate,
                            raw_with_same_rest=full['raw_T']-saved,
                            static_with_same_postpasses=full['static_T']-saved),
           'sha256':{k.relative_to(LAB).as_posix():sha(k) for k in checks}}
    (HERE/'ledger.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['VERIFIED_isolated'],out['PROJECTED'])


if __name__=='__main__':
    main()
