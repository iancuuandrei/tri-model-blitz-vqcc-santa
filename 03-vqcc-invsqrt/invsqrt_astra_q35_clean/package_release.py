#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a local source and evidence archive. Nothing is submitted."""
from pathlib import Path
import hashlib,io,json,tarfile,zipfile
from generator import ROOT,PORTABLE,PORTABLE_SHA,ARCHIVE,ARCHIVE_SHA,sha,check,check_sources

def compare_distribution():
    check(sha(PORTABLE)==PORTABLE_SHA,'source-only digest')
    if not ARCHIVE.exists():return
    check(sha(ARCHIVE)==ARCHIVE_SHA,'original archive digest')
    official=check_sources()
    with tarfile.open(PORTABLE) as reduced,tarfile.open(ARCHIVE) as raw:
        names={p.name for p in reduced.getmembers()}
        for p in raw:
            if '/host_provided/' in p.name:
                data=(official/p.name.split('/host_provided/')[1]).read_bytes()
            else:
                data=reduced.extractfile(p.name).read()
                names.remove(p.name)
            check(data==raw.extractfile(p).read(),'different upstream source '+p.name)
        check(not names,'untracked generator inputs')
def main():
    compare_distribution()
    for sub in ['output','best/output']:
        report=json.loads((ROOT/sub/'official/summary.json').read_text())
        check(report['complete'] and report['total_shots']==601622784,'unfinished verification')
        check(report['circuit_sha256']==sha(ROOT/sub/'invsqrt.kmb'),'candidate changed')
    include=[
        'README.md','FINDINGS.md','ANGLE_PROOF.md','LICENSE','NOTICE','NOTICE.upstream',
        'build.py','generator.py','reproduce.sh','build_kit.sh','certify.py','check_build.py','angle_certificate.py',
        'oriented.py','orientation.py','bias_proof.py','unwrap.py','integer_polish.py','verify_math.py',
        'analysis/polished.json','analysis/independent_proof.json','analysis/unwrap.json','analysis/unwrap_bias.json',
        'analysis/bias_certificate.json','analysis/orientation_best.json','analysis/orientation_trials.json',
        'best/output/build.json','best/output/invsqrt.kmx','best/output/invsqrt.kmb',
        'best/analysis/alloutcome.json','best/analysis/fdiff.json','best/analysis/vqk-reduced.json',
        'best/analysis/audit/levels.json','best/analysis/audit/avenues.json','best/analysis/audit/peak.json',
        'best/analysis/audit/schedule_plateaus.json','best/analysis/audit/schedule_repairs.json',
        'best/analysis/audit/measure-first.json','best/analysis/audit/measure-out.json','best/analysis/audit/recolour.json',
        'analysis/final_audit/levels.json','analysis/final_audit/avenues.json',
        'source_archive.py','package_release.py','rotation_lp.py','audit.py','source_probe.py','stages.py','width_attempts.py',
        'basis_search.py','carry_lab.py','last_row.py','affine_sieve.py','temporal.py','prefix_debt.py',
        'held_debt.py','phase_hunt.py','quadratic.py','expand_windows.py','two_product.py','sharing.py','joint_synth.py',
        'research/source_only.tar.gz','research/source_only.json','build/v155/isr_build_log.json',
        'output/build.json','output/invsqrt.kmx','output/invsqrt.kmb','analysis/alloutcome.json','analysis/fdiff.json',
        'analysis/vqk-reduced.json','analysis/vqk-narrow.json','analysis/stage_ledger.json',
        'analysis/google_increment.json','analysis/width39/avenues.json','analysis/width39/levels.json',
        'analysis/width39/peak.json','analysis/width39/schedule_plateaus.json','analysis/width39/schedule_repairs.json',
        'analysis/width39/recolour.json','analysis/width39/measure-first.json','analysis/width39/measure-out.json',
        'analysis/rawfit/lp.json','analysis/carry5280/lp.json','analysis/carry5261/lp.json',
        'analysis/carry5280/sign_screen.json','analysis/carry5280/parity_subspace.json','analysis/temporal_narrow.json',
        'analysis/angle_certificate.json','analysis/angle_proof_check.json','analysis/width_attempts.json',
        'analysis/quad39.log','analysis/joint_synth.log','analysis/two.log','analysis/sharing.log','analysis/held.log',
    ]
    for d in ['build/v155/LICENSES','output/official','best/output/official']:
        include.extend(f.relative_to(ROOT).as_posix() for f in (ROOT/d).iterdir() if f.is_file() and f.suffix not in ('.error','.stderr'))
    names=sorted(set(include))
    out=ROOT/'invsqrt_source_and_evidence.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        hashes=[]
        for name in names:
            src=ROOT/name
            check(src.is_file() and src.resolve().is_relative_to(ROOT) and not src.is_symlink(),'missing or invalid release file '+name)
            check(src.suffix not in ('.so','.pyd','.exe','.dll','.o','.pyc'),'external binary')
            z.write(src,name)
            hashes.append(sha(src)+'  '+name)
        z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
    with zipfile.ZipFile(out) as z:
        check(z.testzip() is None,'damaged zip')
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,n=line.split('  ',1)
            check(hashlib.sha256(z.read(n)).hexdigest()==h,n)
    print(out.name,out.stat().st_size,sha(out))
if __name__=='__main__':main()
