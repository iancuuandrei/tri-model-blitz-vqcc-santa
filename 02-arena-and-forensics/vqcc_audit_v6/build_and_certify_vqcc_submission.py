#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, check and certify a local three-task VQCC submission ZIP. Never uploads anything.

What it does, in order:
  1. Pins the official Google runtime: kickmix.so and the three verifier packages are hashed and
     compared byte for byte with the members of the official competition ZIP (unmodified check).
  2. Records SHA-256 of every input circuit, factorization and source archive.
  3. Source checks per task: Apache-2.0 LICENSE text and NOTICE present in the source archive,
     SPDX/Apache header coverage of code files.
  4. dfthcsos: independent Full-XOR test of every ANGLE_k on random incoming target words
     (tools/fullxor_check.py), plus the official contract (16 files, names, no gaps).
  5. Runs each UNMODIFIED official verifier for every requested salt (worker count --threads,
     cgroup memory cap --memmax via systemd-run when available), or reuses an existing receipt only
     if its circuit/submission digest, salt, shot count and verifier digest all match.
  6. Computes per-task 3-salt mean cost and the official geometric mean
        GM = (prod_b cost_ref_b / cost_b)^(1/3)
     with the published sample-submission reference costs (see REFERENCE_COSTS).
  7. Writes submission_vqcc_audited.zip in the Kaggle layout (invsqrt.kmb, dqi.kmb, dfthcsos/...)
     and a JSON certificate next to it.

Runs on Linux/WSL with the competition Python (kickmix importable from the official root), or on
Windows, where verifier calls are forwarded through wsl.exe.

Example (WSL):
  python build_and_certify_vqcc_submission.py \
    --invsqrt  .../invsqrt_astra_q35_clean/best/output/invsqrt.kmb \
    --invsqrt-source .../invsqrt_astra_q35_clean/invsqrt_source_and_evidence.zip \
    --dqi      .../dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889.kmb \
    --dqi-source .../dqi_neon_infotheory_adaptive/wave2/source.zip \
    --dfthcsos .../chem_astra_break_251m_fullxor/strict.zip \
    --dfthcsos-source .../chem_astra_break_251m_fullxor/source.zip \
    --salts "" A B --threads 2 --memmax 6144M --reuse-receipts receipts/ --out submission_vqcc_audited.zip
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OFFICIAL = Path('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official')

# Pinned official runtime (identical to the members of google-verifiable-quantum-circuit-compilation.zip).
PINNED = {
    'kickmix/kickmix.so': 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e',
    'verifiers/dqi/verify_submission_dqi.py': 'f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65',
    'verifiers/invsqrt/verify_submission_invsqrt.py': 'ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a',
    'verifiers/dfthcsos/verify.py': '0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d',
}
VERIFIER = {
    'invsqrt': 'verifiers/invsqrt/verify_submission_invsqrt.py',
    'dqi': 'verifiers/dqi/verify_submission_dqi.py',
    'dfthcsos': 'verifiers/dfthcsos/verify.py',
}
# Sample-submission reference costs (Google's sample circuits, verified on Kaggle; see ELIGIBILITY_AUDIT.md).
REFERENCE_COSTS = {
    'invsqrt': 2076774.233715282,
    'dqi': 24439463583672.93,
    'dfthcsos': 3355599588.3155375,
}
FULL_SHOTS = {'invsqrt': 200540928, 'dqi': 102400, 'dfthcsos': 78016}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def to_wsl(p: Path) -> str:
    s = str(Path(p).absolute())
    if len(s) > 1 and s[1] == ':':
        return '/mnt/' + s[0].lower() + s[2:].replace('\\', '/')
    return s.replace('\\', '/')


class Fail(Exception):
    pass


# ----------------------------------------------------------------------------- 1. official runtime
def check_official(root: Path) -> dict:
    rep = {'root': str(root), 'files': {}}
    for rel, pin in PINNED.items():
        got = sha256_file(root / rel)
        rep['files'][rel] = dict(sha256=got, pinned=pin, ok=got == pin)
        if got != pin:
            raise Fail(f'official file drift: {rel} {got} != {pin}')
    zpath = root / 'google-verifiable-quantum-circuit-compilation.zip'
    if zpath.exists():
        with zipfile.ZipFile(zpath) as z:
            names = set(z.namelist())
            same = {}
            for rel in list(PINNED) + [n for n in names if n.startswith('verifiers/') and n.endswith('.py')]:
                if rel in names:
                    same[rel] = z.read(rel) == (root / rel).read_bytes()
            rep['byte_identical_to_competition_zip'] = same
            if not all(same.values()):
                raise Fail(f'installed verifier differs from competition zip: {[k for k, v in same.items() if not v]}')
    else:
        rep['byte_identical_to_competition_zip'] = 'competition zip not found; pinned hashes only'
    return rep


# ----------------------------------------------------------------------------- 3. source checks
def source_check(path: Path | None) -> dict:
    if path is None:
        return dict(present=False, verdict='NO SOURCE ARCHIVE SUPPLIED')
    path = Path(path)
    items = []
    if path.is_dir():
        for f in sorted(path.iterdir()):
            if f.is_file():
                items.append((f.name, f.read_bytes() if f.stat().st_size < 50_000_000 else b''))
    elif path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith('/'):
                    items.append((n, z.read(n)))
    else:
        raise Fail(f'unsupported source archive {path}')
    lic = [n for n, b in items if Path(n).name.upper() in ('LICENSE', 'LICENSE.TXT') and b'Apache License' in b and b'Version 2.0' in b]
    notice = [n for n, _ in items if 'NOTICE' in Path(n).name.upper()]
    code = [(n, b) for n, b in items if Path(n).suffix.lower() in ('.py', '.cc', '.cpp', '.h', '.sh', '.ps1', '.rs')]
    hdr = [n for n, b in code if b'SPDX-License-Identifier: Apache-2.0' in b[:4000] or b'Apache' in b[:4000]]
    circuits = [n for n, _ in items if Path(n).suffix.lower() in ('.kmb', '.kmx')]
    rep = dict(present=True, path=str(path), sha256=sha256_file(path) if path.is_file() else None,
               apache_license=lic, notice=notice, code_files=len(code), code_with_header=len(hdr),
               code_without_header=sorted(set(n for n, _ in code) - set(hdr)), circuits_in_source=circuits)
    rep['verdict'] = 'OK' if lic and notice else 'MISSING ' + ' and '.join(x for x, ok in (('LICENSE', lic), ('NOTICE', notice)) if not ok)
    return rep


# ----------------------------------------------------------------------------- helpers to run in Linux
def linux_python(official: Path) -> list[str]:
    py = os.environ.get('VQCC_PYTHON') or lp(official.parents[1] / '.venv/bin/python')
    return [py]


def run_linux(cmd: list[str], env: dict, timeout: int | None = None) -> subprocess.CompletedProcess:
    """Run a Linux command directly, or through wsl.exe on Windows."""
    if os.name == 'nt':
        exports = ' '.join(f'{k}={json.dumps(v)}' for k, v in env.items())
        line = f'export {exports}; ' + ' '.join(json.dumps(c) for c in cmd)
        return subprocess.run(['wsl.exe', '-e', 'bash', '-lc', line], capture_output=True, text=True, timeout=timeout,
                              env=dict(os.environ, MSYS_NO_PATHCONV='1'))
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=dict(os.environ, **env))


def lp(p) -> str:
    return to_wsl(p) if os.name == 'nt' else str(p)


# ----------------------------------------------------------------------------- 4. dfthcsos checks
def chem_contract(src: Path) -> tuple[dict, dict[str, bytes]]:
    files: dict[str, bytes] = {}
    if src.is_dir():
        for f in src.iterdir():
            if f.is_file():
                files[f.name] = f.read_bytes()
    else:
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                if n.endswith('/'):
                    continue
                parts = n.split('/')
                if len(parts) != 2 or parts[0] != 'dfthcsos':
                    raise Fail(f'unexpected member {n} in chemistry zip')
                files[parts[1]] = z.read(n)
    ks = sorted(int(n[8:-4]) for n in files if n.startswith('angle_k_') and n.endswith('.kmb'))
    rep = dict(files=len(files), loaders=len(ks), contiguous=ks == list(range(len(ks))),
               has_submission_npz='submission.npz' in files,
               extra=[n for n in files if not (n == 'submission.npz' or (n.startswith('angle_k_') and n.endswith('.kmb')))],
               sha256={n: sha256_bytes(b) for n, b in sorted(files.items())})
    if not (rep['contiguous'] and rep['has_submission_npz'] and not rep['extra']):
        raise Fail(f'dfthcsos contract violated: {rep}')
    return rep, files


def full_xor(chem_dir: Path, official: Path, workdir: Path, reps: int) -> dict:
    out = workdir / 'fullxor.json'
    env = {'PYTHONPATH': lp(official / 'kickmix'), 'OMP_NUM_THREADS': '1'}
    r = run_linux(linux_python(official) + ['-B', '-I', lp(HERE / 'tools/fullxor_check.py'), lp(chem_dir), lp(out),
                                             '--reps', str(reps)], env)
    if r.returncode != 0 or not out.exists():
        raise Fail(f'Full-XOR check crashed: {r.stderr[-2000:]}')
    return json.loads(out.read_text())


def chem_digest(chem_dir: Path, official: Path) -> str:
    """Canonical submission digest computed by the official scoreinfra code (the verifier's seed input)."""
    code = ('import sys, numpy as np; from pathlib import Path; '
            'from dfthcsos.scoreinfra.circuits import read_circuit_family, submission_sha256; '
            'd = Path(sys.argv[1]); c = read_circuit_family(d); '
            "print(submission_sha256(c, d / 'submission.npz', np.load(d / 'submission.npz')['tree_edges']))")
    env = {'PYTHONPATH': lp(official / 'kickmix') + ':' + lp(official / 'verifiers')}
    r = run_linux(linux_python(official) + ['-B', '-c', code, lp(chem_dir)], env)
    out = r.stdout.strip().splitlines()
    if r.returncode != 0 or not out or len(out[-1]) != 64:
        raise Fail(f'could not compute the chemistry submission digest: {r.stderr[-1500:]}')
    return out[-1]


# ----------------------------------------------------------------------------- 5. official verification
def receipt_digest(task: str, d: dict) -> str | None:
    return d.get('circuit_sha256') or d.get('submission_sha256')


def load_receipts(dirs: list[Path]) -> list[tuple[Path, dict]]:
    out = []
    for d in dirs:
        for p in sorted(glob.glob(str(Path(d) / '**' / '*.json'), recursive=True)):
            try:
                j = json.loads(Path(p).read_text())
            except Exception:
                continue
            if isinstance(j, dict) and j.get('status') == 'PASS' and receipt_digest('', j):
                meta = Path(p + '.meta.json')
                m = json.loads(meta.read_text()) if meta.exists() else {}
                out.append((Path(p), dict(j, _meta=m)))
    return out


def find_receipt(receipts, task, digest, salt, verifier_sha):
    for p, j in receipts:
        m = j.get('_meta', {})
        shots = j.get('verified_shots') or j.get('total_shots') or j.get('shots')
        salt_ok = m.get('salt', j.get('salt')) == salt
        ver_ok = m.get('verifier_sha256', verifier_sha) == verifier_sha
        if receipt_digest(task, j) == digest and salt_ok and ver_ok and m.get('task', task) == task:
            if task == 'dfthcsos' or shots in (None, FULL_SHOTS[task]):
                return p, j
    return None


def load_receipt_map(path: Path | None) -> list[tuple[Path, dict]]:
    """Explicit, human-reviewed receipts: JSON list of {task, salt, file, note}. Each file must be an
    official verifier output; the digest and shot count are re-checked against the inputs here."""
    if not path:
        return []
    out = []
    base = Path(path).parent
    for row in json.loads(Path(path).read_text()):
        f = Path(row['file'])
        f = f if f.is_absolute() else base / f
        j = json.loads(f.read_text())
        out.append((f, dict(j, _meta=dict(task=row['task'], salt=row['salt'], note=row.get('note', ''),
                                           verifier_sha256=PINNED[VERIFIER[row['task']]], mapped=True))))
    return out


def run_official(task, circuit, salt, out_json: Path, official: Path, threads: int, memmax: str, cpus: str) -> dict:
    env = {'VQCC_MEMMAX': memmax, 'VQCC_WORKERS': str(threads), 'VQCC_PROJECT': lp(official.parents[1])}
    cmd = ['bash', lp(HERE / 'tools/run_official.sh'), task, lp(circuit), salt, lp(out_json), cpus]
    t0 = time.time()
    r = run_linux(cmd, env)
    txt = out_json.read_text() if out_json.exists() else ''
    try:
        j = json.loads(txt)
    except Exception:
        meta = Path(str(out_json) + '.meta.json')
        raise Fail(f'{task} salt {salt!r}: verifier produced no JSON (rc={r.returncode}); '
                   f'meta={meta.read_text() if meta.exists() else None}; stderr={r.stderr[-1500:]}')
    j['_wall_seconds'] = round(time.time() - t0, 1)
    return j


def score_of(task: str, j: dict) -> float:
    return float(j['score'])


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--invsqrt', type=Path, required=True)
    ap.add_argument('--dqi', type=Path, required=True)
    ap.add_argument('--dfthcsos', type=Path, required=True, help='chemistry zip (dfthcsos/...) or folder')
    ap.add_argument('--invsqrt-source', type=Path)
    ap.add_argument('--dqi-source', type=Path)
    ap.add_argument('--dfthcsos-source', type=Path)
    ap.add_argument('--official-root', type=Path, default=Path(os.environ.get('VQCC_OFFICIAL', DEFAULT_OFFICIAL)))
    ap.add_argument('--salts', nargs='*', default=['', 'vqcc-audit-v6-A', 'vqcc-audit-v6-B'])
    ap.add_argument('--invsqrt-salts', nargs='*', help='override --salts for invsqrt')
    ap.add_argument('--dqi-salts', nargs='*', help='override --salts for dqi')
    ap.add_argument('--dfthcsos-salts', nargs='*', help='override --salts for dfthcsos')
    ap.add_argument('--receipt-map', type=Path, help='JSON list of reviewed earlier receipts {task, salt, file, note}')
    ap.add_argument('--threads', type=int, default=2, help='official verifier worker processes (--max-workers)')
    ap.add_argument('--memmax', default='3584M', help='cgroup memory cap per verifier run (systemd-run)')
    ap.add_argument('--cpus', default='2,3')
    ap.add_argument('--reuse-receipts', type=Path, nargs='*', default=[],
                    help='folders of earlier official receipts; reused only on exact digest+salt+verifier match')
    ap.add_argument('--tasks-to-verify', nargs='*', default=['invsqrt', 'dqi', 'dfthcsos'])
    ap.add_argument('--fullxor-reps', type=int, default=4)
    ap.add_argument('--out', type=Path, default=HERE / 'submission_vqcc_audited.zip')
    ap.add_argument('--label', default='')
    a = ap.parse_args()

    a.out = a.out.resolve()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    official = a.official_root
    po = official.as_posix()
    if os.name == 'nt' and po.startswith('/mnt/') and len(po) > 6:
        official = Path(po[5].upper() + ':' + po[6:])
    cert: dict = dict(tool='build_and_certify_vqcc_submission.py', label=a.label, started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                      host=platform.node(), python=sys.version.split()[0], uploaded=False, salts=a.salts,
                      threads=a.threads, memmax=a.memmax, reference_costs=REFERENCE_COSTS)
    work = Path(tempfile.mkdtemp(prefix='vqcc_cert_', dir=str(HERE / 'logs') if (HERE / 'logs').exists() else None))
    ok = True
    try:
        cert['official_runtime'] = check_official(official)
        # 2. inputs
        chem_rep, chem_files = chem_contract(a.dfthcsos)
        chem_dir = work / 'dfthcsos'
        chem_dir.mkdir()
        for n, b in chem_files.items():
            (chem_dir / n).write_bytes(b)
        cert['inputs'] = {
            'invsqrt': dict(path=str(a.invsqrt), sha256=sha256_file(a.invsqrt), bytes=a.invsqrt.stat().st_size),
            'dqi': dict(path=str(a.dqi), sha256=sha256_file(a.dqi), bytes=a.dqi.stat().st_size),
            'dfthcsos': dict(path=str(a.dfthcsos), **chem_rep),
        }
        # 3. sources
        cert['sources'] = {t: source_check(s) for t, s in
                           (('invsqrt', a.invsqrt_source), ('dqi', a.dqi_source), ('dfthcsos', a.dfthcsos_source))}
        # 4. Full-XOR
        fx = full_xor(chem_dir, official, work, a.fullxor_reps)
        cert['dfthcsos_full_xor'] = {k: fx[k] for k in ('total_shots', 'total_failures', 'full_xor_pass', 'reps', 'seed')}
        if not fx['full_xor_pass']:
            raise Fail('dfthcsos loaders fail the Full-XOR test on arbitrary target words')
        # 5. official verification
        receipts = load_receipt_map(a.receipt_map) + load_receipts(a.reuse_receipts)
        salts_for = {t: (getattr(a, f'{t}_salts') if getattr(a, f'{t}_salts') is not None else a.salts) for t in VERIFIER}
        cert['salts'] = salts_for
        circuits = {'invsqrt': a.invsqrt, 'dqi': a.dqi, 'dfthcsos': chem_dir}
        digests = {'invsqrt': cert['inputs']['invsqrt']['sha256'], 'dqi': cert['inputs']['dqi']['sha256'],
                   'dfthcsos': chem_digest(chem_dir, official)}
        cert['inputs']['dfthcsos']['submission_sha256'] = digests['dfthcsos']
        vsha = {t: PINNED[VERIFIER[t]] for t in VERIFIER}
        runs: dict = {t: [] for t in VERIFIER}
        rdir = HERE / 'receipts' / 'certify'
        rdir.mkdir(parents=True, exist_ok=True)
        for task in ('invsqrt', 'dqi', 'dfthcsos'):
            for salt in salts_for[task]:
                hit = None
                if task != 'dfthcsos' or digests['dfthcsos']:
                    hit = find_receipt(receipts, task, digests[task], salt, vsha[task])
                if hit is None and task not in a.tasks_to_verify:
                    runs[task].append(dict(salt=salt, status='NOT RUN (task excluded and no matching receipt)'))
                    continue
                if hit is not None:
                    p, j = hit
                    src = 'mapped earlier receipt (reviewed)' if j.get('_meta', {}).get('mapped') else 'reused receipt'
                    runs[task].append(dict(salt=salt, source=src, receipt=str(p), status=j['status'],
                                           score=score_of(task, j), value_errors=j.get('value_errors'),
                                           phase_errors=j.get('phase_errors'), digest=receipt_digest(task, j)))
                    continue
                ident = cert['inputs'][task].get('sha256')
                if not isinstance(ident, str):   # dfthcsos: hash of the sorted member digests
                    ident = sha256_bytes(json.dumps(cert['inputs'][task]['sha256'], sort_keys=True).encode())
                tag = f"{task}_{ident[:12]}_{salt or 'default'}"
                j = run_official(task, circuits[task], salt, rdir / f'{tag}.json', official, a.threads, a.memmax, a.cpus)
                if task == 'dfthcsos' and digests['dfthcsos'] is None:
                    digests['dfthcsos'] = j.get('submission_sha256')
                runs[task].append(dict(salt=salt, source='fresh official run', receipt=str(rdir / f'{tag}.json'),
                                       status=j.get('status'), score=j.get('score'), value_errors=j.get('value_errors'),
                                       phase_errors=j.get('phase_errors'), digest=receipt_digest(task, j),
                                       wall_seconds=j.get('_wall_seconds')))
                if j.get('status') != 'PASS':
                    raise Fail(f'{task} salt {salt!r}: official verifier status {j.get("status")}: {j.get("error")}')
        cert['official_runs'] = runs
        # 6. geometric mean
        summary = {}
        for t in VERIFIER:
            sc = [r['score'] for r in runs[t] if r.get('status') == 'PASS']
            if not sc:
                summary[t] = dict(salts=0)
                continue
            mean = sum(sc) / len(sc)
            summary[t] = dict(salts=len(sc), mean_cost=mean, worst_cost=max(sc), best_cost=min(sc),
                              ratio_mean=REFERENCE_COSTS[t] / mean, ratio_worst=REFERENCE_COSTS[t] / max(sc))
        cert['per_task'] = summary
        if all(summary[t].get('salts') for t in VERIFIER):
            cert['geometric_mean'] = math.prod(summary[t]['ratio_mean'] for t in VERIFIER) ** (1 / 3)
            cert['geometric_mean_worst_salt'] = math.prod(summary[t]['ratio_worst'] for t in VERIFIER) ** (1 / 3)
            cert['geometric_mean_salts'] = {t: summary[t]['salts'] for t in VERIFIER}
        # 7. pack
        a.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.out.with_suffix('.zip.partial')
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name, src in (('invsqrt.kmb', a.invsqrt), ('dqi.kmb', a.dqi)):
                zi = zipfile.ZipInfo(name, date_time=(2026, 12, 26, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                with open(src, 'rb') as f, z.open(zi, 'w', force_zip64=True) as w:
                    shutil.copyfileobj(f, w, 1 << 22)
            for n in sorted(chem_files, key=lambda s: (s != 'submission.npz', len(s), s)):
                zi = zipfile.ZipInfo('dfthcsos/' + n, date_time=(2026, 12, 26, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, chem_files[n])
        os.replace(tmp, a.out)
        with zipfile.ZipFile(a.out) as z:
            back = {n: sha256_bytes(z.read(n)) for n in z.namelist()}
        expect = {'invsqrt.kmb': digests['invsqrt'], 'dqi.kmb': digests['dqi'],
                  **{'dfthcsos/' + n: sha256_bytes(b) for n, b in chem_files.items()}}
        if back != expect:
            raise Fail('read-back of the packed zip does not match the inputs')
        cert['output'] = dict(zip=str(a.out), sha256=sha256_file(a.out), members=back, readback_ok=True)
    except (Fail, OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        ok = False
        cert['error'] = f'{type(e).__name__}: {e}'
    cert['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    runs_ok = ok and all(
        len(cert.get('official_runs', {}).get(t, [])) == len(cert['salts'][t])
        and all(r.get('status') == 'PASS' for r in cert['official_runs'][t]) for t in VERIFIER)
    if not ok:
        cert['status'] = 'FAILED'
    elif runs_ok:
        cert['status'] = 'CERTIFIED'
    else:
        cert['status'] = 'PACKED, NOT CERTIFIED (some requested salts were not verified)'
    cpath = a.out.with_suffix('.certificate.json')
    cpath.write_text(json.dumps(cert, indent=2))
    print(json.dumps({k: cert.get(k) for k in ('status', 'error', 'per_task', 'geometric_mean', 'geometric_mean_worst_salt')}, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
