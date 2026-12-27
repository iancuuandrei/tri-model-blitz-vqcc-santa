# SPDX-License-Identifier: Apache-2.0
"""Build the source-only plan generator (adapted from the baseline build.py).
Extra change: with --dead, --k is accepted so that loaders can be compiled one at a
time against a table whose earlier batches were already fixed by other planners."""
from pathlib import Path
import shutil,subprocess,re
HERE=Path(__file__).resolve().parent
SRC=HERE/'vendor'/'jakedamico-vqcc'
H=SRC/'gen/dfthcsos'
OUT=HERE/'build38'
def build():
    OUT.mkdir(exist_ok=True)
    for f in ['engine38.h','gf2.h']:shutil.copyfile(H/f,OUT/f)
    plan=(H/'plan.h').read_text().split('inline void emit_forms(')[0]
    plan=plan.replace('#include "kit/circ.h"','').replace('#include "kit/gen.h"','')
    plan+='\n} // namespace vq\n#endif\n'
    mod='// Modified to isolate classical plan synthesis, without a circuit runtime.\n'
    (OUT/'plan.h').write_text(mod+plan)
    cpp=(H/'compile.cc').read_text().replace('#include "kit/gen.h"','#include <iostream>\n#include <numeric>\n#include <set>')
    assert cpp.count('            Gen g;')==1
    cpp=cpp[:cpp.index('            Gen g;')]+'''            if (!chosen.wires.empty()) throw std::runtime_error("Only full-XOR plans are allowed");
            fprintf(stderr, "%s k=%zu cost=%zu\\n", from.c_str(), size_t(k), size_t(best));
''' + cpp[cpp.index('            row.set("engine", from);'):]
    cpp=re.sub(r'^ +row.set\("(instructions|sha256)".*?;\n','',cpp,flags=re.M)
    refuse='            if (!only.empty()) throw std::runtime_error("--dead compiles every loader in order (each one\'s written words are the next one\'s previous words); --k is refused");\n'
    assert cpp.count(refuse)==1
    cpp=cpp.replace(refuse,'')
    (OUT/'compile.cc').write_text(mod+'// Also: --k is accepted together with --dead (caller sequences the loaders).\n'+cpp)
    cmd=['g++','-std=c++20','-O3','-march=native','-pthread','-I'+str(SRC),'-I'+str(H),str(OUT/'compile.cc'),'-o',str(OUT/'plan')]
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)
if __name__=='__main__':build()
