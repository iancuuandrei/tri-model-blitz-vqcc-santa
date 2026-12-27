# SPDX-License-Identifier: Apache-2.0
"""Full midpoint readback in the standalone, non-official simulator.
Run from the root of a built source tree, with native Kickmix on PYTHONPATH.
"""
from pathlib import Path
import sys,subprocess,json
sys.path.insert(0,str(Path.cwd()))
import wide_check as w
from provision import sha
import inspect
def generate():
    src=inspect.getsource(w.prepare)
    src=src.replace('b.z(x[0]);b.z(x[17])',"b.info_tag('inverse');b.z(x[0]);b.z(x[17])")
    ns=dict(vars(w))
    exec(compile(src,'<wide with tag>','exec'),ns)
    return ns['prepare']()
C=r"""
        if(t==0x06){
            // Distinct pairs are encoded in increasing order x+4096*y.
            auto mul=[](uint32_t x,uint32_t y){
                uint32_t v=0;
                for(;y;y>>=1){if(y&1)v^=x;x<<=1;if(x&4096)x^=0x1053;}
                return v;
            };
            for(uint32_t lane=0;lane<256;lane++){
                uint32_t input=bt*256+lane;
                uint32_t x=input&4095,y=input>>12,z=0;
                for(int bit=0;bit<24;bit++)z|=uint32_t((Q(Sq[bit])[lane/64]>>(lane%64))&1)<<bit;
                uint32_t a=z&4095,b=z>>12;
                uint32_t lo=mul(x,a)^mul(2048,mul(y,b)), hi=mul(x,b)^mul(y,a)^mul(y,b);
                if((input==0&&z!=0)||lo!=uint32_t(input!=0)||hi!=0)throw std::runtime_error("inverse mismatch");
            }
            for(uint32_t w=0;w<k.nq;w++)if(!isreg[w]){
                for(int j=0;j<W;j++)if(Q(w)[j])throw std::runtime_error("midpoint junk");
            }
            midpoint_count++;
        }
"""
src=Path('kmbsim.cpp').read_text()
a='            if (t == 0x06)'
assert src.count(a)==1
src=src.replace('int main(int argc, char** argv) {','int main(int argc, char** argv) { int midpoint_count=0;')
src=src.replace(a,C+'\n'+a)
a='    printf("{\\"shots'
assert src.count(a)==1
src=src.replace(a,'    if(midpoint_count!=65536)throw std::runtime_error("missing midpoint");\n'+a)
Path('tmp/check_mid.cpp').write_text(src)
subprocess.run(['g++','-std=c++20','-O3','-march=native','-static','tmp/check_mid.cpp','-o','tmp/check_mid.exe'],check=True)
p,f=generate()
run=subprocess.run([str(Path('tmp/check_mid.exe').resolve()),'verify',str(p),str(f)],check=True,text=True,capture_output=True)
report=json.loads(run.stdout);print(report,flush=True)
assert report['shots']==1<<24 and report['value_errors']==report['phase_errors']==0
report.update(input_sha256=sha(f),circuit_sha256=sha(p),simulator_source_sha256=sha(Path('tmp/check_mid.cpp')),
 midpoint_bits=24,midpoint_mismatches=0,midpoint_dirty=0,probe='all midpoint values by field multiplication plus a phase marker at bits 0 XOR 17',scope='every input, sampled measurement masks')
Path('receipts/inv24_midpoint.json').write_text(json.dumps(report,indent=2))


