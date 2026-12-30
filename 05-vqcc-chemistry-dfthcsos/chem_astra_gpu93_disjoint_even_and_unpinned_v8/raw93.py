# SPDX-License-Identifier: Apache-2.0
"""Fresh unmodified raw-FCIDUMP evaluation, independent of all cached arrays."""
from receipt92 import *
def main():
    checkenv()
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
    for arg in sys.argv[1:]:
        item,*alias=arg.split('=')
        path=(HERE/item).resolve()
        assert path.is_relative_to(HERE)
        f=path.with_suffix('.cpu.json')
        old=json.loads(f.read_text())
        rec=table(path,inputs)
        assert rec['sha256']==old['sha256'] and rec['official']==old['official'] and rec['passes']==old['passes']
        rec.update(reference_reparsed=True,original_receipt_sha256=digest(f),metrics_equal_exactly=True,
            raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),raw_script_sha256=digest(__file__))
        savejson(path.with_suffix('.raw.json'),rec)
        for tag in alias:
            assert rec['passes'] and '/' not in tag and '\\' not in tag and not (HERE/(tag+'.json')).exists()
            savejson(HERE/(tag+'.json'),rec)
        print(item,rec['official'],rec['passes'],rec['process'],flush=True)
if __name__=='__main__':main()
