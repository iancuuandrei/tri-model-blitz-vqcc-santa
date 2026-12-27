"""Publish reproducible code and hash the diagnostic evidence. No network activity."""
import json,zipfile,hashlib,sys
from pathlib import Path
from package import emit,sha
from summarize import main as summarize
def verify():
    if '--refresh' not in sys.argv:sys.argv.append('--refresh')
    emit()
    summarize()
    reports=['source.zip','METHOD.md','TRAINING.md','LICENSE','NOTICE','inputs.json','environment.json',
             'expected.json','RESULTS.json','official-math.json','bounds.json','live-rectangles.json',
             'screen.json','continuous.json','long45-trees.json','clean/reproduced.json',
             'clean/strict-continuous.json','clean/loader/wide-comparison.json']
    for stem in ('diagnostic','diagnostic_wide'):
        reports += ['loader/'+stem+ext for ext in ('.proof.json','.negative.json','.receipt.json','.zip')]
    for path in ('extra-official.json','last-official.json','tight.json','strong-bound.json','middle.json','tolerant.json','clean/loader/comparison.json'):
        if Path(path).exists():reports.append(path)
    reports += [p.as_posix() for p in Path('.').glob('*-measured.npz')]
    reports += [p.as_posix() for p in Path('clean').glob('*-measured.npz')]
    reports += sorted(p.as_posix() for p in Path('.').glob('*.log')
                      if p.name not in {'package.log','preflight.log','release.log'})
    reports += ['loader/build.log','loader/wide.log','loader/pilot.log','clean/cold.log','clean/direct.log',
                'clean/loader/widecompare.log','clean/finish.log','clean/extra.log']
    lines=[sha(p)+'  '+p for p in sorted(set(reports))]
    Path('SHA256SUMS.txt').write_text('\n'.join(lines)+'\n')
    with zipfile.ZipFile('source.zip') as z:
        for x in z.namelist():
            assert not x.endswith(('.dll','.plan','.exe','.kmb','.npz','.npy','.so'))
            if x.endswith(('.py','.cc','.inc','.sh')):
                s=z.read(x)
                for name in (b'guarded.npz',b'boost_9_127_48_pos.npz',b'spaces.json'):
                    assert name not in s,(x,name)
    assert not Path('best.zip').exists()
    for row in lines:
        digest,file=row.split('  ',1)
        assert sha(file)==digest,file
    print('Manifest entries',len(lines),'source archive',sha('source.zip'),flush=True)
if __name__=='__main__':verify()
