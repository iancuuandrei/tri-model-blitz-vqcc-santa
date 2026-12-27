# SPDX-License-Identifier: Apache-2.0
"""Build a standalone Kickmix artifact from Python source."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from decode import Decoder
from reversed_decoder import TransposedDecoder

BASE = 'dqi_moonshot_sub1000q'
DEFAULT = [7, 6, 6, 6, 5, 5]


def emit(chunks, name=BASE, dry=False, transpose=False):
    from contextlib import nullcontext
    with (nullcontext() if dry else Path(name+'.kmx').open('w', encoding='ascii', newline='\n', buffering=4 << 20)) as dst:
        cls = TransposedDecoder if transpose else Decoder
        d = cls(None if dry else dst.write)
        d.run(chunks)
    result = dict(chunks=chunks, transposed=transpose, qubits=d.peak, toffoli=sum(d.cost.values()),
                  stages=dict(d.cost), peak=dict(d.width))
    print(result, flush=True)
    if not dry:
        Path(name+'.estimate.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def pack(name=BASE):
    import kickmix as km
    from dqi.verify_submission_dqi import ProblemSpecDQI, validate_registers
    record = json.loads(Path(name+'.estimate.json').read_text())
    path = Path(name+'.kmb')
    # One bulk read is faster on WSL/DrvFS than parsing through many small reads.
    c = km.Circuit(Path(name+'.kmx').read_bytes().decode('ascii'))
    stats = c.operation_statistics()
    assert c.num_qubits == record['qubits']
    assert stats.num_toffoli_like == record['toffoli'] and 'Z_POW' not in stats
    validate_registers(c, ProblemSpecDQI.benchmark_instance())
    print('Packing', len(c), stats, flush=True)
    import io
    buf = io.BytesIO()
    c.to_file(buf, format='kmb')
    path.write_bytes(buf.getbuffer())
    del buf
    record.update(bits=c.num_bits, registers=c.num_registers, gates=dict(stats), instructions=len(c),
                  bytes=path.stat().st_size)
    with path.open('rb') as src:
        record['sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
    Path(name+'.build.json').write_text(json.dumps(record, indent=2)+'\n')
    print(record, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default=BASE)
    ap.add_argument('--transpose', action='store_true')
    ap.add_argument('--chunks', nargs='+', type=int, default=DEFAULT)
    ap.add_argument('--stage', choices=['emit', 'pack', 'both', 'estimate'], default='both')
    args = ap.parse_args()
    start = time.perf_counter()
    if args.stage in ('emit', 'both', 'estimate'):
        emit(args.chunks, args.name, args.stage == 'estimate', args.transpose)
    if args.stage in ('pack', 'both'):
        pack(args.name)
    print(f'{time.perf_counter()-start:.3f} s', flush=True)
