# SPDX-License-Identifier: Apache-2.0
"""Optional Windows transport for a congested WSL shared drive.

Only the island is writable during packing and verification. Source files are
transferred byte for byte and validated by sha256sum before the official CLI.
All temporary Linux files disappear with the private mount namespace.
"""
from pathlib import Path
import hashlib
import io
import os
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RUNTIME = Path(r'D:\uv-python\cpython-3.13.13-linux-x86_64-gnu')
B = '/mnt/d/tri-model-blitz/04-google-quantum-vqcc'
ISLAND = B + '/dqi_arena/island_astra_moonshot_sub1000q'
EXPECTED = {'transposed.kmb', 'transposed.build.json', 'transposed.times', 'results_transposed.json',
            'official_sources.sha256', 'tests_native.log', 'economics.json', 'structured.json',
            'transport.sha256', 'runtime.log'}

# The inner namespace has the original absolute venv and official-source paths.
# Both point to read-only copies. The only writable mount is private to this process.
INNER = r"""
set -eu
export PYTHONHOME="$PWD/runtime" PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" HOME="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$B/data/official/kickmix:$B/data/official/verifiers"
py="$B/.venv/bin/python"
sha256sum --quiet -c transport.sha256
"$py" -B -c 'import numpy, kickmix, sys, build
print(sys.version, sys.executable, numpy.__version__, kickmix.__file__, flush=True)
build.pack("transposed")' > runtime.log
cat runtime.log >&2
bash verify.sh transposed results_transposed.json transposed.times >&2
ln transposed.kmb dqi_moonshot_sub1000q.kmb
ln transposed.build.json dqi_moonshot_sub1000q.build.json
ln results_transposed.json results_dqi_moonshot.json
"$py" -B -m unittest -v test_moonshot.Native > tests_native.log 2>&1 || cat tests_native.log >&2
"$py" -B evidence.py >> tests_native.log 2>&1 || cat tests_native.log >&2
cat tests_native.log >&2
tar -cf - transposed.kmb transposed.build.json transposed.times results_transposed.json official_sources.sha256 tests_native.log economics.json structured.json transport.sha256 runtime.log
"""
OUTER = r"""
set -eu
export B=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
tar -xzf - --no-same-owner
exec bwrap --die-with-parent --ro-bind / / --bind "$PWD" "$PWD" --chdir "$PWD" \
    --ro-bind "$PWD/.venv" "$B/.venv" --ro-bind "$PWD/data/official" "$B/data/official" \
    -- /bin/bash run_inner.sh
"""


def submit(pipe):
    digests = []
    with tarfile.open(fileobj=pipe, mode='w|gz', bufsize=1 << 20, compresslevel=1) as tar:
        def add_bytes(name, data, executable=False):
            meta = tarfile.TarInfo(name)
            meta.size = len(data)
            meta.mode = 0o755 if executable else 0o644
            tar.addfile(meta, io.BytesIO(data))
            digests.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')

        def include(path, name, executable=False):
            add_bytes(name, path.read_bytes(), executable)

        def tree(root, target, exclude=()):
            for p in sorted(root.rglob('*')):
                rel = p.relative_to(root)
                if '__pycache__' in rel.parts or rel.parts[0] in exclude:
                    continue
                if p.is_file() and p.suffix != '.pyc':
                    include(p, target+'/'+rel.as_posix())

        include(RUNTIME/'bin/python3.13', '.venv/bin/python', True)
        include(PROJECT/'.venv/pyvenv.cfg', '.venv/pyvenv.cfg')
        tree(RUNTIME/'lib/python3.13', 'runtime/lib/python3.13', ('site-packages', 'ensurepip', 'idlelib'))
        sp = '.venv/lib/python3.13/site-packages/'
        for folder in ('numpy', 'numpy.libs', 'numpy-2.5.5.dist-info'):
            tree(PROJECT/sp/folder, sp+folder)
        for rel in ('kickmix/kickmix.so', 'verifiers/dqi/verify_submission_dqi.py',
                    'verifiers/dqi/dqi_reference_circuit.py'):
            name = 'data/official/'+rel
            include(PROJECT/name, name)
        for name in ('build.py', 'field.py', 'synth.py', 'series.py', 'search.py', 'decode.py',
                     'reversed_decoder.py', 'check.py', 'test_moonshot.py', 'evidence.py', 'verify.sh',
                     'transposed.estimate.json', 'transposed.kmx'):
            include(HERE/name, name)
        add_bytes('run_inner.sh', INNER.encode())
        add_bytes('transport.sha256', ''.join(digests).encode())


def main():
    if HERE.name != ISLAND.rsplit('/', 1)[-1] or PROJECT.name != '04-google-quantum-vqcc':
        raise ValueError('Run from the named arena directory')
    out = HERE/'transposed_qa'
    out.mkdir(exist_ok=True)
    if out.resolve().parent != HERE:
        raise ValueError('Expected an ordinary subdirectory')
    cmd = ['wsl.exe', '--cd', '/', '--exec', 'bwrap', '--unshare-user', '--die-with-parent',
           '--bind', '/', '/', '--tmpfs', ISLAND, '--chdir', ISLAND, '--', '/bin/bash', '-c', OUTER]
    with (out/'runner.log').open('wb') as log:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as proc:
            try:
                submit(proc.stdin)
                proc.stdin.close()
                print('Sent source and runtime', flush=True)
                seen = set()
                with tarfile.open(fileobj=proc.stdout, mode='r|', bufsize=1 << 20) as tar:
                    for m in tar:
                        if not m.isfile() or m.name not in EXPECTED or m.name in seen:
                            raise ValueError(m.name)
                        target = out/m.name
                        if target.resolve().parent != out or target.is_symlink():
                            raise ValueError(target)
                        data = tar.extractfile(m).read()
                        assert len(data) == m.size
                        target.write_bytes(data)
                        seen.add(m.name)
                        print(m.name, m.size, flush=True)
                proc.stdout.read()
                if proc.wait() or seen != EXPECTED:
                    raise RuntimeError(f'Incomplete verification run. Missing {EXPECTED-seen}')
            finally:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
    print((out/'results_transposed.json').read_text())


if __name__ == '__main__':
    main()
