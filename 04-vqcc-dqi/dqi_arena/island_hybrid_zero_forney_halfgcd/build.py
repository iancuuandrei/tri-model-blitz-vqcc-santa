# SPDX-License-Identifier: Apache-2.0
"""Stream the circuit, load with Kickmix, validate and serialize the result."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from decoder import Decoder
from tight import Tight
from double_drop import TwoDrops


STEM = 'dqi_hybrid_world_record'


def generate(name=STEM,dry=False,t=35,m=4095,engine=Tight,sink=None,check=False):
    start = perf_counter()
    buf = None if dry else io.StringIO()
    c = engine(None if dry else buf.write,m=m)
    c.run(t)
    info = dict(qubits=c.peak,bits=c.maxbit,toffoli=sum(c.t.values()),
                stages=dict(c.t),width=dict(c.width),engine=engine.__name__)
    print(json.dumps(info),flush=True)
    if dry:
        return info
    import kickmix as km
    from dqi.verify_submission_dqi import ProblemSpecDQI,validate_registers
    print('Emission',perf_counter()-start,buf.tell(),flush=True)
    circ = km.Circuit(buf.getvalue())
    buf.close()
    stats = circ.operation_statistics()
    assert 'Z_POW' not in stats and stats.num_toffoli_like == info['toffoli']
    assert circ.num_qubits == c.peak and circ.num_bits == c.maxbit
    spec = ProblemSpecDQI.benchmark_instance(n=2*t,m=m)
    validate_registers(circ,spec)
    print('Parsing',perf_counter()-start,stats,flush=True)
    path = Path(name+'.kmb')
    with io.BytesIO() as data:
        circ.to_file(data,format='kmb')
        binary = data.getbuffer()
        info.update(num_ops=len(circ),registers=circ.num_registers, gates=dict(stats),
                    bytes=len(binary),sha256=hashlib.sha256(binary).hexdigest())
        if check:
            previous = json.loads(Path(name+'.build.json').read_text())
            assert previous == info, (previous,info)
            assert path.stat().st_size == len(binary)
        elif sink is None:
            path.write_bytes(binary)
        else:
            written = sink.write(binary)
            if written != len(binary):
                raise OSError('Incomplete output stream')
        del binary
    if not check:
        Path(name+'.build.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Final',perf_counter()-start,info,flush=True)
    return circ


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--estimate',action='store_true')
    parser.add_argument('--name')
    parser.add_argument('--recheck',action='store_true',help='Compile and compare the build receipt without replacing the artifact')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--unfused',action='store_true')
    mode.add_argument('--max-drops',type=int,choices=(1,2),default=1)
    opt = parser.parse_args()
    engine = Decoder if opt.unfused else TwoDrops if opt.max_drops==2 else Tight
    default_name = STEM if engine is Tight else 'comparison_'+engine.__name__.lower()
    generate(opt.name or default_name,opt.estimate,engine=engine,check=opt.recheck)

