# SPDX-License-Identifier: Apache-2.0
"""Call tracer for the grand-fusion generator: INFO_TAG markers at entry/exit of decoder functions, plus a side file
with the qubit operands of every traced call and of every field product. Tags do not change any gate, qubit
allocation or simulation result; they only make positions in the emitted .kmb addressable.

Uses sys.monitoring (PEP 669): PY_START/PY_RETURN only, and each code object that is not traced is disabled after
its first event, so untraced code (and every C call into the builder) runs at full speed.

Installed from code/component.py (see instrument_hook.py):  spy.install(builder, out_dir) ... spy.finish()
Tags: '@c<k>' at call k, '@r<k>' at its return, '@p<j>' before field product j (accumulate_product).
"""
import os, pickle, sys, time
import kickmix as km

TOOL = 4
ROOT_MARKERS = ('/conf_build/', '/fixed_input/', '/code/')
SKIP = {
    'accumulate_product', 'parity_pivot', 'xor_product', 'apply_inplace_linear', 'xor_linear', 'transform',
    'native_place', 'flat', 'chart', 'ev', 'pad', 'add', 'mul', 'scale', 'rows_from_columns', 'power_rows', 'kernel',
    'multiplication_tensor', 'tensor24', 'phase_product', 'phase_linear', 'bits_of', 'compose', 'apply_linear',
    'tensor_value', 'parity', 'emit_mixed_terms', 'add_scaled', 'constant_columns', 'evaluate_low', 'high_terms',
    'evaluation_rows', 'add_constant', 'axpy', 'trim', 'padd', 'pmul', 'pscale', 'pdivmod', 'pmod', 'peval', 'inv',
    'div', 'sqrt', 'trace', 'kmul', 'kadd', 'kscale', 'kinv', 'knorm', 'reduce', 'quotient', 'stage', 'stamp',
    'shift_to_native', 'point_l', 'basis', 'interp', 'hroot', 'trace_row', 'scan_chart', 'interpolator',
    'tail_scalar', 'invrows', 'rows', 'small_mul', 'power', 'geometry', 'mv', 'inverse', 'transpose', '__init__',
    '__getattr__', 'alloc_qubits', 'g', 'wrapper', 'marked', 'selected', 'desc', 'cx', 'ccx', 'swap', 'free',
    'counted', 'field_rows', 'node', 'residue_powers', 'evaluation_view', 'pevalK', 'alpha', 'kappa', 't_of',
    'head_at', 'head_coeffs', 'sum_trace', 'quadratic_basis', 'norm_columns', 'bit_matrix', 'xor_same_source_product',
    'invert_binary_columns', 'invert_field_matrix', 'symmetric_tensor', 'make_record',
}
ARG_KEYS = ('div', 'inv', 'recip', 'restore', 'quotient', 'scalar', 'norm', 'erase', 'repay', 'phase', 'closing',
            'prefix', 'cell', 'walk', 'centre', 'border', 'residue', 'head', 'keep', 'product', 'reverse', 'forward',
            'emit', 'step', 'finish', 'zero', 'flag', 'gauge', 'seed', 'swap', 'jet', 'pass', 'old', 'own', 'chart')

_state = {}


def _ids(v, depth=0):
    try:
        if isinstance(v, km.q):
            return [v.id]
        if depth < 3 and isinstance(v, (km.array, list, tuple)) and 0 < len(v) <= 4096:
            if all(isinstance(x, km.q) for x in v):
                return [x.id for x in v]
            sub = [_ids(x, depth + 1) for x in v]
            if all(s is not None for s in sub):
                return sub
    except Exception:
        return None
    return None


def _wanted(code):
    nm = code.co_name
    if nm in SKIP or nm.startswith('<'):
        return False
    fn = code.co_filename
    if any(m in fn for m in ROOT_MARKERS):
        return True
    return fn.startswith('<') and not fn.startswith('<frozen') and fn != '<string>'


def install(builder, out):
    mon = sys.monitoring
    E = mon.events
    _state.update(b=builder, out=str(out), calls=[], products=[], stack=[], t0=time.time())
    calls, stack = _state['calls'], _state['stack']
    tag = builder.info_tag
    want = {}

    def on_start(code, offset):
        w = want.get(code)
        if w is None:
            w = want[code] = _wanted(code)
        if not w:
            return mon.DISABLE
        frame = sys._getframe(1)
        k = len(calls)
        nm = code.co_name
        rec = [nm, os.path.basename(code.co_filename), code.co_firstlineno, len(stack), None]
        low = nm.lower()
        if any(key in low for key in ARG_KEYS):
            fl = frame.f_locals
            args = {}
            for vn in code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]:
                if vn in fl:
                    v = fl[vn]
                    ids = _ids(v)
                    if ids is not None:
                        args[vn] = ids
                    elif isinstance(v, (bool, int)):
                        args[vn] = int(v)
            rec[4] = args
        calls.append(rec)
        stack.append((code, k))
        tag(f'@c{k}')

    def on_return(code, offset, retval):
        w = want.get(code)
        if not w:
            return mon.DISABLE
        if stack and stack[-1][0] is code:
            _, k = stack.pop()
            tag(f'@r{k}')

    mon.use_tool_id(TOOL, 'opus55_spy')
    mon.register_callback(TOOL, E.PY_START, on_start)
    mon.register_callback(TOOL, E.PY_RETURN, on_return)

    # Field products: instrumentation.install() swapped accumulate_product's code to route through the global
    # `_astra_product` of field_tensor; wrapping that global catches every product call however it was imported.
    import field_tensor as ft
    g = ft.accumulate_product.__globals__
    raw = g['_astra_product']
    products = _state['products']

    def counted(builder_, left, right, target, terms=None):
        j = len(products)
        products.append(([q.id for q in left], [q.id for q in right], [q.id for q in target],
                         len(terms) if terms is not None else -1, len(calls) - 1))
        tag(f'@p{j}')
        return raw(builder_, left, right, target, terms)
    want[counted.__code__] = False
    g['_astra_product'] = counted
    _state['raw_product'] = raw
    mon.set_events(TOOL, E.PY_START | E.PY_RETURN)


def finish():
    mon = sys.monitoring
    mon.set_events(TOOL, 0)
    mon.register_callback(TOOL, mon.events.PY_START, None)
    mon.register_callback(TOOL, mon.events.PY_RETURN, None)
    mon.free_tool_id(TOOL)
    out = _state['out']
    with open(os.path.join(out, 'spy_calls.pkl'), 'wb') as f:
        pickle.dump(dict(calls=_state['calls'], products=_state['products']), f, protocol=4)
    print('SPY', len(_state['calls']), 'calls', len(_state['products']), 'products',
          round(time.time() - _state['t0'], 1), 's', 'open', len(_state['stack']), flush=True)
