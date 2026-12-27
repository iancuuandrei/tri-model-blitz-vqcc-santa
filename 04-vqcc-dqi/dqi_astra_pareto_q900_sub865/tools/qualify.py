# SPDX-License-Identifier: Apache-2.0
"""Serial native test gate. The large circuit is mapped once per process.
The two simulator builds must agree on the same baseline shots.
"""
from pathlib import Path
import math, json, hashlib, subprocess, sys, os, re, time
HERE=Path(__file__).resolve().parents[1]
TOOLS=HERE/'tools'; ART=HERE/'evidence'; SRC=HERE/'src';TMP=HERE/'tmp'
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(x,indent=2)+'\n')
    os.replace(tmp,p)
def run_bin(circuit,inputs,name,steps=None):
    before=time.monotonic()
    report=circuit.with_suffix('.resources.json')
    meta=load(report);h=sha(circuit)
    assert h==meta['sha256']
    env={k:v for k,v in os.environ.items() if not k.startswith('KMBSIM_')}
    with (ART/(name+'.log')).open('wb') as log:
        proc=subprocess.run([TOOLS/'kmbsim_wide.exe','verify',circuit,inputs,*([str(steps)] if steps else [])],stdout=subprocess.PIPE,stderr=log,check=True,env=env)
    v=json.loads(proc.stdout)
    assert v['num_qubits']==meta['Q'] and v['static_toffoli']==meta['static_T']
    t={int(i):float(z) for i,z in re.findall(r'\[(\d+)\] ([\d.]+)',(ART/(name+'.log')).read_text())}
    stages={r['stage']:round(t.get(i,0)*v['shots']) for i,r in enumerate(meta['stages'],1)}
    charge=sum(stages.values())/v['shots']
    assert abs(charge-v['mean_toffoli'])<=0.00000051
    multiplier=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
    v.update(circuit_sha256=h,simulator_sha256=sha(TOOLS/'kmbsim_wide.exe'),inputs_sha256=sha(inputs),
             charged_shot_gates=stages,mean_toffoli=charge,seconds=time.monotonic()-before,
             pricing='Projection with 102400-shot zero-error R. Not an official verification.',
             zero_error_score_projection=charge*multiplier*meta['Q']**2)
    write(ART/(name+'.json'),v)
    print(name,h,v['shots'],v['value_errors'],v['phase_errors'],charge,v['zero_error_score_projection'],flush=True)
    return v
def main():
    assert load(ART/'baseline_wide.json')==load(ART/'baseline.json')
    inp=TMP/'control.bin'
    path=SRC/load(SRC/'stack/lowering.json')['selected']
    meta=load(path.with_suffix('.resources.json'))
    assert meta['sha256']==sha(path)
    if 'widths' in sys.argv:
        for alt in sorted([*(SRC/'checkpoints').glob('q*.kmb'),*(SRC/'checkpoints').glob('hold*.kmb')]):
            cert=ART/(alt.stem+'.json')
            if cert.exists() and load(cert)['circuit_sha256']==sha(alt):continue
            v=run_bin(alt,inp,alt.stem)
            assert v['shots']==2048 and v['value_errors']+v['phase_errors']==0
        return
    if 'paired' in sys.argv:
        v=run_bin(path,inp,'paired')
        assert v['shots']==2048 and v['value_errors']+v['phase_errors']==0
        return
    assert meta['Q']==889
    draws=TMP/'draws.bin'
    subprocess.run([sys.executable,'-Bu',TOOLS/'gen_inputs.py',draws,'--circuit-sha',meta['sha256'],'--batches','120'],check=True)
    v=run_bin(path,draws,'prescreen')
    assert v['shots']==30720 and v['value_errors']+v['phase_errors']==0
    assert v['zero_error_score_projection']<310479000000
    print('Native gate satisfied',flush=True)
if __name__=='__main__':main()
