# SPDX-License-Identifier: Apache-2.0
"""Independent invocation of the deterministic synthesis checks using the current receipts."""
from pathlib import Path
import json,runpy,hashlib,psutil
base=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def main():
    path=base/'synthesis'
    file=path/'check.py'
    old=get(path/'receipt.json')
    assert old['check_sha256']==sha(file)
    core=runpy.run_path(str(file))
    T=core['build_table']()
    dec=core['test_decode'](T)
    items=dict(receipt_join=core['receipts'](),direct_ab_both=core['direct_ab'](),decoder_algebra=dec,
        transfer=core['aggregate'](T),state_rank=core['state_bound'](T),low_support=core['span_check'](),corrections=core['edge_audit']())
    for name,value in items.items():
        assert json.loads(json.dumps(value))==old["VERIFIED"][name],name
    assert json.loads(json.dumps(core["baseline"](dec)))==old['PROJECTED']['baseline']
    links=core['hashes']
    assert links['pair_council_05/RESULTS.json']==sha(base/'RESULTS.json')
    z=get(base/'receipts'/'tree_witt.json')['VERIFIED']
    assert z["decoder_cases"]==dec['pairs']==131328 and z['errors']==z['reverse_errors']==0
    assert [t['prefix_pairs'] for t in z['samples']]==[1433600,2156]
    v=dict(scope='Unchanged Astra deterministic computations rerun against current data. No rerun of an official test.',
        fields=list(items)+['baseline'],unchanged_computations=True,recomputed_inputs_sha256=links,
        tree_witt_sha256=sha(base/'receipts'/'tree_witt.json'),peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    print("VERIFIED Astra replay",len(items)+1,"groups, SHA256 results",sha(base/'RESULTS.json'),flush=True)
    (base/'receipts'/'recheck.json').write_text(json.dumps(dict(VERIFIED=v),indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
