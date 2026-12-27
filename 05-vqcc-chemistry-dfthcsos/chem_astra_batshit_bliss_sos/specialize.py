# SPDX-License-Identifier: Apache-2.0
"""Specialize the supplied strict emitter to J=5 and a submitted precision."""
from pathlib import Path
import types
def specialize(b):
    text=Path('strict/emit.py').read_text()
    def change(a,c):
        nonlocal text
        assert a in text,a
        text=text.replace(a,c)
    change("create_quantum_register(7,",f"create_quantum_register({b},")
    change("scratch<=81",f"scratch<={116-5*b}")
    change("46",str(11+5*b))
    change("==7 for j",f"=={b} for j")
    change("i//7",f"i//{b}")
    change("i%7",f"i%{b}")
    change("arbitrary_target_bits=35",f"arbitrary_target_bits={5*b}")
    change("table<128",f"table<{1<<b}")
    mod=types.ModuleType('specialized_emit')
    exec(compile(text,'strict/emit.py','exec'),mod.__dict__)
    return mod
