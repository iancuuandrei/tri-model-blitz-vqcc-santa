# SPDX-License-Identifier: Apache-2.0
"""Single fresh unmodified CPU reader for the entire table ledger, including failures."""
from receipt92 import *
def main():
    checkenv()
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
    audit=json.loads((HERE/'audit.json').read_text())
    out={}
    for key in audit['documents']:
        src=HERE/key
        old=json.loads(src.read_text())
        rec=table(HERE/old['path'],inputs)
        assert old['official']==rec['official'] and old['sha256']==rec['sha256'] and old['passes']==rec['passes']
        rec.update(reference_reparsed=True,original_receipt_sha256=digest(src),metrics_equal_exactly=True,
            raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),raw_script_sha256=digest(__file__))
        out[key]=rec
        print(len(out),key,rec['passes'],peak_rss(),flush=True)
    savejson(HERE/'raw_replays.json',dict(records=out,exact_matches=len(out),process=cpu_info()))
if __name__=='__main__':main()
