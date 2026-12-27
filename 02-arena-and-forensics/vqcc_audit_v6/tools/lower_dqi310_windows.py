# SPDX-License-Identifier: Apache-2.0
"""Run the 310.896B lowering step (local_lower.py stack) with native Windows Python, as the builder's
stack.ps1 does, on the freshly emitted stack/full.kmb from the isolated WSL rebuild.

The WSL attempt under a 4 GiB cgroup was OOM-killed in measure-first (anon-rss 4.18 GB), and the WSL
VM had too little headroom for a higher cap, so this step moves to the host. Only the files the
lowering reads are copied: top-level sources, jet/ macros, stack/code and the emission outputs.
Outputs: stack/local/first.kmb (+ intermediates) and stack/lowering.json in the Windows tree.

usage: python -B lower_dqi310_windows.py
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

WSL = Path(r'\\wsl.localhost\Ubuntu\home\andrei\vqcc_audit_v6\dqi310\T\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b')
A = Path(r'D:\tri-model-blitz\00-alphaevolve-arena\vqcc_audit_v6')
T = A / 'clean_rebuilds' / 'dqi310896' / 'wintree'
X = T / '04-google-quantum-vqcc' / 'sota_strike' / 'dqi_neon_elliptic_sub300b'
OUT = A / 'clean_rebuilds' / 'dqi310896'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def junction(link, target):
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], check=True, capture_output=True)


def remove_tree_safely(root):
    """Unlink the two junctions first (cmd rmdir removes the link, never the target), then refuse to
    delete anything if any link is still present, so official data can never be recursed into."""
    for link in (root / '04-google-quantum-vqcc' / 'data', root / '00-alphaevolve-arena' / 'research' / 'sota_repos'):
        if link.exists() or os.path.lexists(link):
            subprocess.run(['cmd', '/c', 'rmdir', str(link)], check=True, capture_output=True)
    for base, dirs, _ in os.walk(root):
        for d in dirs:
            q = os.path.join(base, d)
            if os.path.islink(q) or os.path.isjunction(q):
                raise RuntimeError(f'refusing to delete: link still present at {q}')
    shutil.rmtree(root)


def main():
    if T.exists():
        remove_tree_safely(T)
    X.mkdir(parents=True)
    junction(T / '04-google-quantum-vqcc' / 'data', Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\data'))
    junction(T / '00-alphaevolve-arena' / 'research' / 'sota_repos', Path(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos'))
    t0 = time.time()
    for f in WSL.iterdir():
        if f.is_file():
            shutil.copy2(f, X / f.name)
    for d in ('notices', 'jet'):
        shutil.copytree(WSL / d, X / d)
    (X / 'stack').mkdir()
    shutil.copytree(WSL / 'stack' / 'code', X / 'stack' / 'code')
    skip = {'jet.json', 'full.resources.json', 'lowering.json'}
    for f in (WSL / 'stack').iterdir():
        if f.is_file() and f.name not in skip:
            shutil.copy2(f, X / 'stack' / f.name)
    full = sha(X / 'stack' / 'full.kmb')
    print('copied in', round(time.time() - t0), 's; full.kmb', full, flush=True)
    assert full == '539eeb30e954fb072218700335a3b8c0d92f8335bd1ba5ee44587f938ec11166'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', BLIS_NUM_THREADS='1', TMP=str(X / 'tmp'), TEMP=str(X / 'tmp'))
    (X / 'tmp').mkdir(exist_ok=True)
    t1 = time.time()
    with open(OUT / 'lowering_windows.log', 'w', encoding='utf-8') as log:
        r = subprocess.run([sys.executable, '-Bu', 'local_lower.py', 'stack'], cwd=X, env=env, stdout=log, stderr=subprocess.STDOUT)
    secs = round(time.time() - t1)
    exp = {'stack/full.kmb': '539eeb30e954fb072218700335a3b8c0d92f8335bd1ba5ee44587f938ec11166',
           'stack/local/jet.kmb': '8b478a8c7db52d7183b512b3819e2583cbdec9530bd4b0e7695542a4367d5464',
           'stack/local/retained.kmb': '62259967b47f9e559111f75014335fc2cf2feab0ffd8e42db114bf62e203728f',
           'stack/local/merged.kmb': '5ca4b95c47258774d49ff1ca80acf5cde92505f068a535f165dafde514bc956b',
           'stack/local/first.kmb': '2ce1b507b6514e9b48a4c727b4fc7963f193e63e089a3f1e10592933016699ba'}
    got = {k: (sha(X / k) if (X / k).exists() else None) for k in exp}
    champ = json.load(open(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\v1_certified_310.896b\fusion_counts.json'))
    mine = json.load(open(X / 'stack' / 'fusion_counts.json'))
    rec = dict(champion='dqi_neon_elliptic_sub300b v1_certified_310.896b',
               steps='WSL ext4: prepare/init_stack/stack_config/wave3_config/jet_macros/test_phase6/emission; '
                     'Windows native Python: local_lower.py stack (as in the builder stack.ps1)',
               python_lowering=sys.version.split()[0], lowering_exit_code=r.returncode, lowering_seconds=secs,
               expected=exp, rebuilt=got, byte_identical={k: got[k] == v for k, v in exp.items()},
               fusion_counts_identical=champ == mine)
    rec['all_identical'] = all(rec['byte_identical'].values())
    if (X / 'stack' / 'lowering.json').exists():
        shutil.copy2(X / 'stack' / 'lowering.json', OUT / 'lowering.json')
    (OUT / 'rebuild_receipt.json').write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == '__main__':
    main()
