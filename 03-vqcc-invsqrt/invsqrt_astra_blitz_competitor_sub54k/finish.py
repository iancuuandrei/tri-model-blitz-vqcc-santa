# SPDX-License-Identifier: Apache-2.0
"""Package reviewed local results only after all official receipts exist."""
from validate import *
def finish():
    main()
    d=read(ROOT/'RESULTS.json');a=d['official']
    receipts=[]
    for r in a['draws']:
        draw=r['salt'].split('-')[-1]
        receipts.append(f"| [{draw}](output/official/{draw}.json) | {r['verified_shots']:,} | {r['toffoli_count']:,.6f} | {r['score']:,.6f} |")
    text=f"""# Q36 Δ/d inverse square root

**Correct, but too expensive.** The Q36 candidate passed all {a['shots']:,} official shots and averaged **{a['mean']:,.6f}**. The requested cutoff is 58,597.44. The previous 62,965 circuit remains the stronger choice. Nothing was uploaded.

[Source archive](source.zip) · [KMB](output/invsqrt.kmb) · [KMX](output/invsqrt.kmx) · [Results and hashes](RESULTS.json) · [Build guide](SOURCE.md)

## Official verification

Each invocation used Google's unmodified verifier at n_p=10, 64 shots for each of 3,133,452 legal inputs, a 5,376-shot batch and two workers. The three salts ran sequentially against the same bytes. All input registers were restored. The worst error reached {100*a['worst_error_ratio']:.6f}% of the allowed tolerance at x=869.

| Salt suffix | Shots | Mean Toffolis | Score |
|---|---:|---:|---:|
{chr(10).join(receipts)}

The final circuit has 36 qubits, 27,474 operations, 33 arbitrary rotations and one direct T gate. Its expected dynamic count is 2,344.5 Toffolis. The measured mean over the official salts is {a['mean_toffoli']:,.6f}. The [two-thread vqk run](output/vqk.json) gave 92,946.445609 over one shot per input.

The [Q35 artifact](q35/invsqrt.kmb) passed [vqk](q35/vqk.json) at 122,022.312750. It went through the independent measurement and QHDL checks. It did not receive another three official runs.

## What worked

The four-guard DIV1 uses 257 expected products, saving 75.5 relative to V30. The verified five-guard build uses 278.5, saving 54. Its DIV2 costs 20 more. The correction raises the bill by 556.5. The main divider and endpoint add further overhead. Replacing just the full BM rows with seven-product equivalents cannot preserve the tested wire values. Each introduces eight independent nonlinear outputs at its boundary.

The denser fifth-order calculation supports a [32-rotation readout](work/lane32.json) costing 224.5459001 rotation equivalents on every input. Only the readout was built for that experiment. The arithmetic model supplies its Y and k values. An [exact rational certificate](analysis/dual_encoded32.json) excludes the analogous simple rotation deletion on the emitted correction within its local phase chart.

[Measured V30 breakdown](FORENSICS.md) · [Algorithm and rank bounds](METHOD.md) · [32 versus 33 rotations](PRECISION.md) · [Chart](bench.html)

## Reproduction and limits

The [rebuild receipt](analysis/rebuild.json) covers a fresh extraction of the source archive, a new full integer and CP-SAT search, fresh LP coefficients and byte-for-byte comparisons of the parent KMX, final KMX and final KMB at both widths. The archived CP-SAT witness is checked by the cold path. The file set includes the Apache-2.0 license and inherited notices. Licensed arithmetic and gate components from the earlier work were reused. The public V30 stream was read solely for the separate count. No competitor binary enters synthesis or the archive.

[Q36 measurement check](output/measurement_proof.json) · [Q36 QHDL](output/alloutcome.json) · [Q35 measurement check](q35/measurement_proof.json) · [Q35 QHDL](q35/alloutcome.json)

The QHDL comparison is a sampled-outcome screen over all legal inputs. It reports no skipped or uncovered activation targets. The separate algebraic check tracks all sign coefficients in the emitted grammar. The QHDL census found four open dirty-AND motifs and a removable Clifford phase, with no proved charged-gate saving across the four tested classes. The local commuting pass removed 5,704 instructions. No contest-eligibility determination or portfolio score is claimed.
"""
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    sels=['README.md','SOURCE.md','METHOD.md','PRECISION.md','FORENSICS.md','RESULTS.json','source.zip','source.zip.sha256',
          'LICENSE','NOTICE','bench.html','dual_audit.py','profile_stream.py','cuts.json','audit_sources.py','validate.py','finish.py']
    extra=['witness.json','lane32.json','precision5.json','exact_phase.json','dense5_1.json','dense5_0.json',
           'rotated5_1.json','rotated4_1.json','angles32.json','angles33.json']
    files=[ROOT/n for n in sels]+[ROOT/'work'/n for n in extra]
    for folder in ('output','q35','analysis'):
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix!='.tmp')
    with zipfile.ZipFile(ROOT/'evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:z.write(f,f.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(ROOT/'evidence.zip') as z:assert z.testzip() is None
    (ROOT/'evidence.zip.sha256').write_text(digest(ROOT/'evidence.zip')+'  evidence.zip\n')
if __name__=='__main__':finish()

