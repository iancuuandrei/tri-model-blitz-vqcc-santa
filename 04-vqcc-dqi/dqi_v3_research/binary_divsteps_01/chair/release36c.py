# SPDX-License-Identifier: Apache-2.0
"""Make a separate public chart release only after the isolated proof."""
from archive36 import *
def stage():
    x=read(ROOT/'receipts/chart.json')['VERIFIED']
    assert x['groups']['weighted']==dict(seen=102400,admitted=102400,s3_singular=0,matched_errors=0,sign_checks=102400*133*13)
    assert x['proof']['power']==9 and x['proof']['delta_T']==x['proof']['delta_Q']==0
    assert all(t['fixed'] for t in x['proof']['regressions'])
    assert read(ROOT/'receipts/gate.json')['PROJECTED']['isolated_margin_after_guard_and_lost_cache']>=500
    inzip=ROOT/'source36b.zip';outzip=ROOT/'source36c.zip'
    assert sha(inzip)=='0fc7651f43244db31a93cf4e191e0d9566dc4d3a002fb9abcec033dd5d0e9ca7'
    assert not outzip.exists() and not (ROOT/'cmain').exists() and not (ROOT/'crepro').exists()
    with zipfile.ZipFile(inzip) as z:
        mods={'coordinate36.py':(ROOT/'chair/coordinate36.py').read_bytes()}
        old='        result=native(builder,syndromes,rotated,**kwargs)'
        changed="""        # R36c. Conjugate the full problem, including the dual of the classical pairing.
        import coordinate36
        power=coordinate36.select()
        labels=coordinate36.push(builder,syndromes,rotated,power)
        result=native(builder,syndromes,labels,**kwargs)
        coordinate36.pop(builder,syndromes,labels,power)"""
        orig=z.read('symmetry.py').decode()
        assert orig.count(old)==1
        mods['symmetry.py']=orig.replace(old,changed).encode()
        mods['NOTICE']=z.read('NOTICE')+b"R36c. New public GF(4096) Frobenius chart in coordinate36.py and symmetry.py, including inverse transpose of the mask labels. No sample or salt inputs. Same arithmetic and same width.\n"
        mods['README36.md']=z.read('README36.md')+b"\nR36c selects a disjoint public chart and transforms the dual masks. The retained original expected.json is historical. Use the independent measured digest for R36c.\n"
        members=sorted([p for p in z.namelist() if p!='SOURCES.sha256']+['coordinate36.py'])
        assert len(set(members))==len(members)==564
        def content(n):return mods[n] if n in mods else z.read(n)
        mods['SOURCES.sha256']=''.join(hashlib.sha256(content(k)).hexdigest()+'  '+k+'\n'for k in members).encode()
        with zipfile.ZipFile(outzip,'x',zipfile.ZIP_DEFLATED) as out:
            for n in members+['SOURCES.sha256']:
                out.writestr(zipfile.ZipInfo(n,(2026,12,29,0,0,0)),content(n),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(outzip) as z:
        assert all(not Path(k).is_absolute() and '..' not in Path(k).parts and Path(k).suffix.lower() not in ('.kmx','.kmb') for k in z.namelist())
        for loc in ('cmain','crepro'):
            (ROOT/loc).mkdir()
            z.extractall(ROOT/loc)
    print('VERIFIED',sha(outzip),sha(ROOT/'cmain/SOURCES.sha256'))
if __name__=='__main__':stage()
