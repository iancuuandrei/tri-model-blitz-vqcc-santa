# SPDX-License-Identifier: Apache-2.0
"""Install the streaming scan and the shared Wave 2 wide first reciprocal."""
from pathlib import Path
from prepare import replace,write
def integrate():
    code=Path("stack/code")
    p=code/"component.py"
    s=replace(p.read_text(),"wave3.install(V7, CE, inst, a.out)",
          "wave3.install(V7, CE, inst, a.out)\nimport trace_scan\ntrace_scan.install(V7, a.out)")
    s=replace(s,"assert phase6.calls==17, phase6.calls","assert phase6.calls==16, phase6.calls")
    write(p,s)
    p=code/"confluent_ext.py"
    s=replace(p.read_text(),"rec['d1'][0] = A.inverse_deferred(b, words[0]); nv(b, words[0], 0)","rec['d1'][0] = self._a0_rec")
    s=replace(s,"nv(b, words[0], 0); A.inverse_closed(b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])",
              "pass  # Restore node zero after the carry is released.")
    s=replace(s,"        carry = builder.alloc_qubits(24)\n        builder.x(carry[0])",
              """        import polarized_gf16_kernels as wide
        ext._a0_rec=wide.gf24_inverse_deferred_171(ext.A,builder,heads[0])
        ext.RQ.node_view(builder,heads[0],0)
        carry = builder.alloc_qubits(24)
        builder.x(carry[0])""")
    s=replace(s,"        builder.free(carry)\n        Public.emit(builder, record['syndromes'], True)",
              """        builder.free(carry)
        import polarized_gf16_kernels as wide
        ext.RQ.node_view(builder,heads[0],0)
        wide.gf24_inverse_closed_a0_233(ext.A,builder,heads[0])
        ext.A.repay_source_masks(builder,heads[0],extraction['d1'][0])
        Public.emit(builder, record['syndromes'], True)""")
    write(p,s)
if __name__=="__main__":integrate()
