# SPDX-License-Identifier: Apache-2.0
"""Build a source-only plan generator. Does not read netlists or archived plans."""
from pathlib import Path
import numpy as np
import hashlib,shutil,subprocess,re,sys

HERE=Path(__file__).resolve().parent
REPOS=HERE/'vendor'
SRC=REPOS/'jakedamico-vqcc'
H=SRC/'gen/dfthcsos'
GENERATED=HERE/'build'
def build():
    GENERATED.mkdir(exist_ok=True)
    for f in ['engine38.h','gf2.h']:
        shutil.copyfile(H/f,GENERATED/f)
    plan=(H/'plan.h').read_text().split('inline void emit_forms(')[0]
    plan=plan.replace('#include "kit/circ.h"','').replace('#include "kit/gen.h"','')
    plan+='\n} // namespace vq\n#endif\n'
    mod='// Modified to isolate classical plan synthesis, without a circuit runtime.\n'
    (GENERATED/'plan.h').write_text(mod+plan)
    cpp=(H/'compile.cc').read_text().replace('#include "kit/gen.h"','#include <iostream>\n#include <numeric>\n#include <set>')
    assert cpp.count('            Gen g;')==1
    cpp=cpp[:cpp.index('            Gen g;')]+'''            if (!chosen.wires.empty()) throw std::runtime_error("Only full-XOR plans are allowed");
            fprintf(stderr, "%s k=%zu cost=%zu\\n", from.c_str(), size_t(k), size_t(best));
''' + cpp[cpp.index('            row.set("engine", from);'):]
    cpp=re.sub(r'^ +row.set\("(instructions|sha256)".*?;\n','',cpp,flags=re.M)
    (GENERATED/'compile.cc').write_text(mod+cpp)
    cmd=['g++','-std=c++20','-O3','-march=native','-pthread','-I'+str(SRC),'-I'+str(H),'build/compile.cc','-o','build/plan']
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)
def words(f='public.npz',name='words.npy'):
    if Path(f).name=='public.npz':
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()=='ac97465f1d42cd5301387d7b5345e9bd3146bc2c69321536fecd3b73b460f8ba'
    d=np.load(f)
    np.save(name,np.ascontiguousarray(d['angle_words'],np.int64))

if __name__=='__main__':
    words()
    build()
