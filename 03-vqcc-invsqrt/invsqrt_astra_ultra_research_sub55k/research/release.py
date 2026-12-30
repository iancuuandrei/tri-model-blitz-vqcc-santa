# SPDX-License-Identifier: Apache-2.0
"""Make a self-contained, byte-pinned source release from a validated candidate."""
from common import *
import zipfile,shutil,re
from io import BytesIO
def projection_doc(a):
    if not a.get('inverse_projection'):return ''
    extra = ('- The sixteenth DIV1 update rounds from its first discarded bit. The restored workspace retains the virtual input to update 14 across the four inverse updates. The digit parity and the two scale decoders reflect that change.\n' if a.get('div1_j16') else '')
    if a.get('alias11'):
        extra+=('- Phase 11 now uses a parity of switch differences in the first shift permutation. The inverse shifts expose a different expression for the same masked parity on every affected input. This removes the special x=4 transvection in both directions. The DIV2 dividend on that input is now 131069. In folded.py the two incoming majorities of rows 3 and 1 are exchanged. This caps the partial eight-bit sum at 255 before introducing the next digit.\n')
    return extra+('- The high quotient uses 24 residual bits on the way in and 23 on the way out. '
            'The discarded column supplies a third carry wire. Four small product programs switch between complement frames. '
            'Their cumulative XOR restores the signs owed by the endpoint. The w22 pivot itself pays two additional measurement signs. '
            'The idle-bit selector excludes the three earlier high values that are absent from this inverse. '
            'The signed phase, amplitude-free computational path and resource checks all run on the lowered circuit.\n')
def doc(n,d,c,v,a):
    return f"""# Inverse square root on 36 qubits

This Apache-2.0 Python generator builds a Kickmix phase oracle for the 22-bit input x, with legal values 1 through {N:,}. The source archive has no circuit input, gate dump, solver dependency or network step. The parent is Astra #69. Its credits and license notices are preserved.

## Build and verify

Extract to a new directory. Use CPython 3.13 and NumPy {np.__version__}. Run the following in that directory.

    python -I -B check.py

The launcher disables CUDA, bounds CPU numerical libraries to one thread and runs each check in a fresh process. It verifies the manifest, rebuilds the circuit using exact arithmetic, counts the final instructions by stage and verifies the expected hashes in expected.sha256. It also checks the product programs, small inputs and dyadic boundaries.

The standalone build steps are available individually.

    python -B rebuild.py manifest
    python -B build.py
    python -B ledger.py output
    python -B rebuild.py

The distributable binary is output/invsqrt.kmb. Its SHA-256 digest is `{c['kmb_sha256']}`.

## Stronger independent checks

With the external QHDL scripts directory set in QHDL_SCRIPTS, run the following command. The reader qhdl_bitsim.py and its local dependencies are external to this archive.

    python -I -B check.py --proof

The proof checks all {N:,} values in disjoint batches. It enumerates each combination of the three overflow measurement bits. The remaining repair outcomes are checked by local sign coefficients and equality of the computational state at branch rejoins. The phase check independently reconstructs all physical rotation selectors and checks the signed modular 64-bit error and the clean output register. The final accounting walks the emitted text using exact rational probabilities.

In WSL, set VQCC_BASE to the local Google benchmark project. Set VQK_BINARY to the local vqk executable if needed. The following command checks the official Kickmix binary round trip and runs a single local vqk shot at every input.

    bash check.sh

This local pass and the 64-shot Google verifier exercise different sample counts. The verification receipts are separate from the generator.

## Implementation

- vendor/norm_root.py uses seven scale coordinates and seven records for the inverse shifts. The final low scale product is rebuilt with probability three quarters. The local sign checker explicitly enumerates a control measured within the last repair interval.
- front.py and vendor/invsqrt_fc_narrow.py defer one DIV1 sign to the next inverse row and recycle restored low columns in DIV1 and DIV2.
- The inverse of the first DIV2 row leaves three low carries alive. The scale decoder in scale.py consumes them in two phases and erases each by measurement while its controls are available. The arithmetic result is unchanged.
- folded.py uses a shared overflow measurement. It can retire the next overflow sooner on one outcome. The second release is represented by distinct early and late measurement bits.
- The upper two cubic bits use their original products. In the folded magnitude code A B D, the low bit is A XOR B. This frees a workspace line during the fourth correction row. The exceptional pre-division addresses are pinned to the original arithmetic profile.
- idle.py accumulates {len(a['model']['taps'])} taps of live digits in the low numerator line before the row at shift zero. Each update uses X or CNOT and has an adjoint in the generated inverse. bm.py applies the least significant phase on the final sign before the output permutation.
- angles.py solves the 34 active equalities with rational arithmetic and rounds to integer ticks. The endpoint decoder in scale.py uses two products and a conditioned cubic sign on the second branch.
- residue.py and folded.py reconstruct the missing carry and both high lift bits in one eight-product network. Its first projection adds U7 to folded digits 2, 3 and 4. A cofactor stays in the future sign wire through the low lift bit. verify_logic.py checks the expanded grid and domain.py checks the actual reachable inputs.
- The endpoint streams the zero residue class in two orders, retains the high scale predicate for restoration, and uses the lower-cost inverse q18 circuit in shear.py. These endpoint changes are from the Neon follow-up on #65.
- In endpoint.py, q18 is measured inside the w23 calculation. Two product features go to the spare wires. Their signs are paid when the missing inputs return. The inverse q19 calculation overwrites w22 and defers the last two signs until bm.py restores w22. These four-product programs were obtained by a separate finite search on the 48 reachable input combinations at each cut.
- In bm.py, the fourth quotient tail update uses the first discarded divisor digit. Removing the virtual low position saves one arithmetic product forward and 1.5 on the inverse. The selector taps, active phase rows and high-scale decoder are fitted to the revised word. The pre-DIV2 calibration in exception.py retains the prior arithmetic for the isolated small input.
{projection_doc(a)}- The final static circuit contains {v['num_ops']:,} operations and {c['measurements']:,} measurement sites. Expected arithmetic is {c['expected']:.6f} Toffoli-like gates. Its {c['phases']['arbitrary']} non-Clifford rotations and {c['phases']['direct_t']} direct T gate consume {c['rotation_equivalents']+c['phases']['direct_t']/4:.9f} additional equivalents. The exact expected-count score using the verifier's floating cost formula is {c['analytical_score']:.9f}. Finite-shot scores fluctuate slightly.

The minimum unsigned slack is {d['margin']:,} ticks of size 2^-64 turns, first attained at x = {d['worst_margin_x']:,}. The maximum relative use of the tolerance is {d['max_ratio']:.12f} at x = {v['worst_x']:,}.
"""
def package(n,publish=False):
    assert re.fullmatch('[a-z][a-z0-9_]*',n)
    z=BASE/'work'/n;o=z/'output'
    f=lambda nm:json.loads((o/(nm+'.json')).read_text())
    d,c,p=f('domain'),f('cost_proof'),f('measurement_proof')
    v=json.loads((BASE/f'receipts/vqk_{n}.json').read_text())
    a=json.loads((BASE/f'receipts/{n}_basis.json').read_text())
    assert a['magnitude_low']=='A XOR B'
    assert sha(o/'invsqrt.kmb')==c['kmb_sha256']==v['circuit_sha256']==f('stages')['kmb_sha256']
    assert v['verified_shots']==N and not v['failed_shots'] and d['margin']==v['min_margin_units']
    assert d['input_restored'] and d['scratch_clean'] and d['rows']==N and d['phase_mismatches']==0
    assert sha(o/'invsqrt.kmx')==c['kmx_sha256']==p['kmx_sha256']==d['kmx_sha256']
    assert p['residual_signs']==0 and len(p['scenarios'])==8 and p['domain']==N
    assert a['model']['fit']['min_margin']==d['margin'] and f('affine_proof')['rows']==N
    files={}
    for file in sorted(z.rglob('*')):
        k=file.relative_to(z).as_posix()
        if not file.is_file() or file.is_symlink():continue
        if k.startswith(('LICENSES/','vendor/')) and '__pycache__' not in k or (file.parent==z and (k=='LICENSE' or file.suffix=='.py' and k!='activation.py')):
            files[k]=file.read_bytes()
    for k,rel in [('check.sh','local_check.sh'),('check.py','release_check.py'),('memory_limit.py','guard.py')]:
        files[k]=(BASE/'research'/rel).read_bytes()
    files['README.md']=doc(n,d,c,v,a).encode()
    notice="""Inverse square root for VQCC, December 2026.
Released under the Apache License, Version 2.0.
Derived from the clean-room Astra #69 Python generator. The changes are
a delayed DIV1 measurement repair, early return of restored carry targets,
cascaded measured overflow, affine low cubic rounding, an in-flight low
numerator parity, direct phase on the last decision and recalibration of
the post classifier and rotation angles. Includes the second-round Neon
wire-lifetime and overflow schedules. The scale decision also reuses three
DIV2 carries across an inverse row boundary. This release adds the new
six-product carry recovery and the Neon endpoint routing, inverse q18 and
classifier changes for #65. The inverse NORM uses the Astra #65 follow-up
with compressed controls, shared swap records and conditional cleanup.
A joint eight-product network replaces the separate carry and lift recovery.
This revision also retires q18 and w22 within two digit transformations
and distributes their sign corrections across the later inverse stages.
MAIN uses the first discarded digit in the fourth suffix row. Its steering
mask, precision coefficients and exponent classifier have been refitted.
The analysis and packaging scripts
add explicit CPU and memory limits and bounded all-input proofs.
All historical numbers in the following notices refer to earlier versions.

"""
    if a.get('inverse_projection'):
        notice=notice.replace('The analysis and packaging scripts', 'The compressed inverse of the high quotient and the shared endpoint\nphase corrections use an asymmetric word width in reduced.py.\nThe analysis and packaging scripts')
    if a.get('div1_j16'):
        notice=notice.replace('The analysis and packaging scripts', 'The four-row DIV1 inverse and the associated recalibration of both\nscale classifiers are in front.py, scale.py and vendor/imodel.py.\nThe analysis and packaging scripts')
    if a.get('alias11'):
        notice=notice.replace('The analysis and packaging scripts','The endpoint uses the natural dividend at x=4, a measured switch\nparity for phase 11 and an alternative sign formula at the inverse\npermutation. The low carry assignment is changed in folded.py.\nThe analysis and packaging scripts')
        files['README.md']=files['README.md'].replace(b'The pre-DIV2 calibration in exception.py retains the prior arithmetic for the isolated small input.',b'The three smallest inputs retain the original normalization constants.')
    files['NOTICE']=notice.encode()+(z/'NOTICE').read_bytes()
    mods=[]
    for k,raw in list(files.items()):
        if not k.endswith('.py'):continue
        parent=BASE/'r69'/k
        if parent.exists() and parent.read_bytes()==raw:continue
        mods.append(k)
        lines=raw.decode('utf-8-sig').replace('\r\n','\n').splitlines(keepends=True)
        i=int(lines[0].startswith('#!'))
        if lines[i].startswith('# SPDX'):i+=1
        lines.insert(i,'# Modified for the December 2026 VQCC inverse square root research release.\n')
        files[k]=''.join(lines).encode()
    files['expected.sha256']=''.join(f'{sha(o/k)}  output/{k}\n' for k in ('invsqrt.kmb','invsqrt.kmx','parent.kmx','stages.json')).encode()
    files['MANIFEST.sha256']=''.join(f'{digest(files[k])}  {k}\n' for k in sorted(files)).encode()
    archive=BytesIO()
    with zipfile.ZipFile(archive,'w') as zp:
        for k,raw in sorted(files.items()):
            assert not k.lower().endswith(('.kmx','.kmb','.pyd','.so','.pyc','.zip'))
            zi=zipfile.ZipInfo(k,date_time=(2026,12,27,0,0,0))
            zi.create_system=3;zi.external_attr=(0o100755 if k.endswith('.sh') else 0o100644)<<16
            zp.writestr(zi,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    b=archive.getvalue()
    out=BASE/'scratch'/('release_'+n+'.zip')
    out.write_bytes(b)
    test=BASE/'work'/('clean_'+n)
    test.mkdir(exist_ok=False)
    with zipfile.ZipFile(out) as zp:
        assert zp.testzip() is None
        for path in zp.namelist():
            assert (test/path).resolve().is_relative_to(test)
            zp.extract(path,test)
    write(n+'_package',dict(name=n,files=len(files),modified=sorted(mods),source_sha256=digest(b),binary_sha256=c['kmb_sha256'],
                        bytes=len(b),manifest=digest(files['MANIFEST.sha256']),output_manifest=files['expected.sha256'].decode().splitlines()))
def publish(n):
    assert re.fullmatch('[a-z][a-z0-9_]*',n)
    archive=BASE/'scratch'/('release_'+n+'.zip')
    test=BASE/'work'/('clean_'+n)
    meta=json.loads((BASE/f'receipts/{n}_package.json').read_text())
    v=json.loads((BASE/f'receipts/vqk_{n}.json').read_text())
    assert sha(archive)==meta['source_sha256']
    for row in meta['output_manifest']:
        d,k=row.split('  ')
        assert d==sha(test/k)==sha(BASE/'work'/n/k)
    raw=test/'output/invsqrt.kmb'
    assert sha(raw)==meta['binary_sha256']==v['circuit_sha256']
    assert (test/'replay.log').exists() and 'expected.sha256 OK' in (test/'replay.log').read_text(encoding='utf-8-sig')
    prior=BASE/'receipts/published.json'
    for k,inp,label in [('source.zip',archive,'source_sha256'),('invsqrt.kmb',raw,'binary_sha256')]:
        target=BASE/k
        if target.exists():
            assert prior.exists() and sha(target)==json.loads(prior.read_text())[label]
        tmp=BASE/'scratch'/('approved_'+k+'.tmp')
        shutil.copyfile(inp,tmp)
        tmp.replace(target)
    write('published',dict(name=n,source_sha256=sha(BASE/'source.zip'),binary_sha256=sha(BASE/'invsqrt.kmb'),
                          clean_output_sha256=sha(raw),clean_replay=sha(test/'replay.log')))
if __name__=='__main__':
    (publish if 'publish' in sys.argv else package)(sys.argv[1])
