# SPDX-License-Identifier: Apache-2.0
"""Isolated test dependencies. Only arithmetic definitions from the #76 archive.
No filesystem extraction, simulator bindings, binary circuit, or verifier.
"""
from pathlib import Path
import ast, dataclasses, hashlib, sys, json, zipfile
from functools import cache, lru_cache
from types import SimpleNamespace as NS, ModuleType

ROOT = Path(__file__).resolve().parents[2] / 'source76'
RUNS = ROOT/'stack/fixed_input/runs'
BLOCK = RUNS/'20261118T033800Z-dqi-block-source'
OUTER = RUNS/'20261118T032100Z-dqi-outer-splice'
sys.path[:0] = [str(x) for x in (ROOT, BLOCK, OUTER)]
from quadratic import M, Place, places, deflate, pad
from source_maps import inverse, transpose, mv
from compact_finish import kmul, point_l, factors, basis

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def select(data, name, wanted, scope):
    tree = ast.parse(data, name)
    chosen = [node for node in tree.body if isinstance(node, (ast.FunctionDef,ast.ClassDef))
              and node.name in wanted]
    assert len(chosen) == len(wanted)
    exec(compile(ast.Module(body=chosen, type_ignores=[]), name, 'exec'), scope)

def module(name, **bindings):
    mod = ModuleType(name)
    vars(mod).update(bindings)
    sys.modules[name] = mod
    return mod

def pick(z, name):
    key, = [k for k in z.namelist() if k.endswith('/'+name+'.py') and '/controller_work/' in k]
    return z.read(key).decode()

field = NS(mul=M.mul, invert=M.inv, square=lambda v: M.mul(v,v), degree=12, modulus=0x1053)
def gf(k):
    assert k == 12
    return field
km = module('kickmix', array=list, GF2Field=gf)
pack = ROOT/'vendor/dqi_source.zip'
assert digest(pack) == '49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
with zipfile.ZipFile(pack) as z:
    T = module('tower_inverse', cache=cache)
    select(pick(z,'field_tensor'), 'field_tensor', {'parity_pivot','accumulate_product'}, vars(T))
    select(pick(z,'tower_inverse'), 'tower_inverse',
           {'phase_product','apply_inplace_linear','rows_from_columns'}, vars(T))
    select(pick(z,'quantum_reciprocal'), 'quantum_reciprocal', {'xor_linear'}, vars(T))
    module('quantum_reciprocal', xor_linear=T.xor_linear)
    X = NS(cache=cache, F=field)
    raw = pick(z,'extension24_tensor')
    exec(compile(raw[raw.index('def trace('):raw.index('return tuple(terms)',raw.index('def multiplication_tensor('))+len('return tuple(terms)')], 'extension24_tensor','exec'), vars(X))
    P = NS(FIELD=field, cache=cache, accumulate_product=T.accumulate_product)
    select(pick(z,'modular_quadratic_direct'), 'modular_quadratic_direct',
           {'convert_tensor','product'}, vars(P))
    A = module('test_native_arithmetic', Tensor=X, Prior=P, cache=cache,
               DEFAULT_DELTA=2048, dataclass=dataclasses.dataclass)
    select(pick(z,'gf24_nested_norm'), 'gf24_nested_norm',
           {'tensor24','product','Record','make_record','emit_prefix',
            'free_product_mask','repay_product_input'}, vars(A))
TERMS = json.loads((ROOT/'tower_terms.json').read_text())['terms']
assert len(TERMS)==42 and len(A.tensor24(2048))==99
def xor_product(b, x, y, w):
    T.accumulate_product(b, x, y, w, TERMS)

T.xor_product = xor_product
T.kernel = lambda n: TERMS
# Uncalled dependencies when only installing the converter dispatch.
T.init_norm = T.erase_norm = None
module('field_tensor', invert_binary_columns=None)
import polarized_gf16_kernels as wave

def scope(O, CE=None):
    f = dict(km=km, M=M, Place=Place, places=places, pad=pad, inverse=inverse,
             transpose=transpose, mv=mv, kmul=kmul, basis=basis, factors=factors, point_l=point_l,
             O=O, CE=CE, _border=lambda *args:None,
             apply_inplace_linear=T.apply_inplace_linear, rows_from_columns=T.rows_from_columns,
             xor_linear=T.xor_linear, xor_product=xor_product, phase_product=T.phase_product, lru_cache=lru_cache)
    for name, a, end in [('emit_source.py','@lru_cache(None)\ndef cols','\ndef source_walk'),
                         ('emit_fusion.py','@lru_cache(None)\ndef interpolator','\ndef update_residues'),
                         ('emit_finish_member.py','@lru_cache(None)\ndef hroot','\ndef final_cells')]:
        raw = (BLOCK/name).read_text()
        exec(compile(raw[raw.index(a):raw.index(end)],str(BLOCK/name),'exec'), f)
    import held_phase_splice
    held_phase_splice.change(f,'timed-mask')
    wave.install_converter_hooks(f)
    return f


class Builder:
    """Bit-sliced, one Python int per wire. Classical wires start at index 889."""
    def __init__(self, shots, seed):
        import random
        self.rng = random.Random(seed)
        self.shots = shots
        self.state = [0]*889
        self.phase = self.ccx_count = self.cx_count = self.swaps = 0
        self.peak = self.num_allocated_qubits = 865
        self.masks = []
        self.classical = set()

    def alloc_qubits(self,n):
        j = self.num_allocated_qubits
        assert j+n <= 889 and not any(self.state[j:j+n])
        self.num_allocated_qubits += n
        self.peak = max(self.peak, self.num_allocated_qubits)
        return list(range(j,j+n))

    def alloc_bits(self,n):
        result = list(range(len(self.state),len(self.state)+n))
        self.state += [0]*n
        self.classical.update(result)
        return result

    def bit_store(self, w, x):
        assert not x
        for j in w:
            assert j in self.classical
            self.state[j] = 0

    def free(self,w):
        if w[0] >= 889:
            for j in w:
                self.classical.remove(j)
            return
        assert w == list(range(self.num_allocated_qubits-len(w), self.num_allocated_qubits))
        assert not any(self.state[q] for q in w)
        self.num_allocated_qubits -= len(w)

    def cx(self, x, y):
        if type(x) is int:
            assert x!=y
            self.state[y] ^= self.state[x]
            self.cx_count += 1
        else:
            for a,c in zip(x,y,strict=True):
                self.cx(a,c)

    def swap(self, x, y):
        if type(x) is int:
            self.state[x],self.state[y] = self.state[y],self.state[x]
            self.swaps += 1
        else:
            for a,c in zip(x,y,strict=True):
                self.swap(a,c)

    def ccx(self, x, y, z):
        assert x!=y and x!=z and y!=z and max(x,y,z)<self.num_allocated_qubits
        self.state[z] ^= self.state[x] & self.state[y]
        self.ccx_count += 1

    def cz(self, x, y):
        if type(x) is int:
            self.phase ^= self.state[x] & self.state[y]
        else:
            for a,c in zip(x,y,strict=True):
                self.cz(a,c)

    def ccz(self, x, y, z):
        assert x in self.classical
        self.phase ^= self.state[x] & self.state[y] & self.state[z]

    def hmr(self, w, mask):
        for q,j in zip(w,mask,strict=True):
            assert j in self.classical
            m = self.state[j] = self.rng.getrandbits(self.shots)
            self.phase ^= self.state[q] & m
            self.state[q] = 0
            self.masks.append(m)

    def lanes(self,w):
        return [sum(((self.state[j]>>k)&1)<<i for i,j in enumerate(w)) for k in range(self.shots)]

    def put(self,w,values):
        for i,j in enumerate(w):
            self.state[j] = sum(((v>>i)&1)<<k for k,v in enumerate(values))

    def check(self):
        assert self.num_allocated_qubits==865 and self.peak==889
        assert not any(self.state[865:889]) and not self.classical
