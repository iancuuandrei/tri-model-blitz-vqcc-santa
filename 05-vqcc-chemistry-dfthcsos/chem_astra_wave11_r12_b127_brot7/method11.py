# SPDX-License-Identifier: Apache-2.0
from evidence import *
def write():
    data=readings()[0]
    with zipfile.ZipFile(R/'evidence.zip')as z:
        a=json.loads(z.read('audit.json'));reb=json.loads(z.read('replay/comparison.json'))
    cert=a['certificates'];cmp=a['local_only']
    def mk(names):
        rows=[]
        for n in names:
            d=data[n];nr,b,c=d['shape']
            rows.append(f"| {n} | {nr} × {b} × {c} | {76+nr*b:,} | {(76+nr*b+7)//8} / {(76+nr*b+15)//16} | {1000*d['error_1']:.6f} | {1000*d['error_2']:.6f} | {d['lambda_eff']:.6f} | {d['T_heur']:,} | {'Pass' if d['chemistry_pass'] else 'Fail'} |")
        return '\n'.join(rows)
    def table(labels):
        lines=[]
        for name in labels:
            z=cmp.get(name) or cert[name]
            lines.append(f"| {name} | {z['J']} | {len(z['mixed_ranks'])} | {z['pairs']:,} | {z['high']:,} | {z['CCX_per_pass']-z['pairs']-z['high']} | {z['CCX_per_pass']:,} | {z['max_width']} | {z['negative_rejections']} |")
        return '\n'.join(lines)
    def report(name):
        z=cert[name];r=z['official'];m=r['metrics']
        return f"| {name}.zip | {r['num_qubits']} | {r['resources']['heuristic_toffoli']:,} | {z['CCX_per_pass']:,} | {int(r['toffoli_count']):,} | {m['lambda_eff']:.12f} | {r['score']:,} |"
    def salts_table():
        lines=[]
        for name in names:
            z=cert[name]
            for s in z['salts']:
                lines.append(f"| {name} | {s['salt'] or 'Empty string'} | PASS | {z['official']['verified_shots']:,} | {s['peak_rss_KiB']:,} |")
        return '\n'.join(lines)
    fastest=cert['best']['official'];strict=cert['full32']['official']
    score=fastest['score'];s2=strict['score']
    limit=lambda x:math.ceil((x/(412*fastest['lambda_eff'])-6517)/2)-1
    m=fastest['metrics']
    text=f"""# High-R seven-bit FeMoCo from raw integrals

The best sequential build scored **{score:,}**. The stricter arbitrary-word XOR build scored **{s2:,}**. Both passed Google's unmodified local verifier on all three salts. Both beat the supplied #37 reference of 340,382,332.1451611. The #42 reference of 332,507,004.3423207 and the requested 290M, 275M and 265M targets remain ahead. No leaderboard submission or upload took place.

## Choose the contract before using a ZIP

- **full32.zip** is the strict submission. Each ANGLE circuit XORs the prescribed delta into any incoming 42-bit word value at all 1,727 valid addresses. There are no word controls, no Z_POW and no residual measurement phases.
- **best.zip** uses the high sign bits of incoming words as controls. Every circuit is proved for its exact forward and reverse transitions on the verifier's sequential chain. It fails the stronger arbitrary-word contract. For example, on zero input to ANGLE_1 outside the prescribed chain the independent reader found {read(R/'best.packets.json')['loaders'][1]['zero_input_xor_mismatches']:,} addresses with an incorrect arbitrary-word result. Use full32.zip wherever the general XOR condition applies.
- The supplied host clarification motivated the sequential experiment. The local circuits.py documentation specifies general XOR, while its implementation exercises the sequential chain. The host discussion text could not be independently retrieved here. Local PASS establishes the tested verdict only.

Both builds use R = 13, B = 127, C = 32, brot = 7, J = 6 and 13 circuits. The final batch explicitly clears three padding words. The selector has 11 qubits. Peak loader width is 127. The heuristic is 337 outer preparation, 4,230 inner preparation and 1,950 Givens Toffolis. The total is 6,517 plus twice the per-pass CCX count. The official score multiplies that total by 412 and the effective normalization.

| File | Q | Heuristic | CCX/pass | Total Toffolis | λ_eff | Official score |
|---|---:|---:|---:|---:|---:|---:|
{report('full32')}
{report('best')}

The sequential result measured e₁ = {m['error_1']*1000:.12f} mHa, e₂ = {m['error_2']*1000:.12f} mHa, E_gap = {m['E_gap']:.12f} Ha and Λ = {m['Lambda']:.12f}. The e₂ margin is only **{20-m['error_2']*1000:.9f} mHa**. The gap margin is {m['E_gap']-3.914898:.9f} Ha. These results are specific to the measured stack. The JSONs preserve the small floating-point differences between sign gauges.

At fixed chemistry and Q, a score below 290M requires at most {limit(290e6):,} CCX per pass. The sequential build would need to save {5351-limit(290e6):,} more. The corresponding limits for 275M and 265M are {limit(275e6):,} and {limit(265e6):,}. This calculation is an arithmetic budget for the selected shape, with no claim of a circuit lower bound.

## Cold sweep

The five 11–15 group experiments each began at the requested width from a fresh pivoted Cholesky solve using only the two hash-checked Google chemical files. The 12-group copy variants held the quantized projectors and absorbed direction fixed. No continuous-rank obstruction appeared, so the conditional nine-group backup was unnecessary. The chronologically first passing table was r14-31joint. Its SHA-256 is `{data['r14-31joint']['sha256']}`.

The table uses Google's WSL implementation of evaluate_dfthc_angle_words with actual integer one- and two-body words. The bank column lists the counts for groups of 8 and 16 addresses respectively. Chemical pass is separate from circuit verification.

| Trial | R × B × C | A | Banks 8 / 16 | e₁ mHa | e₂ mHa | λ_eff | Heuristic | Chemistry |
|---|---|---:|---:|---:|---:|---:|---:|---|
{mk(['r11-39joint','r12-36jointc34','r12-36joint','r12-36jointc37','r12-36jointc38','r13-33joint','r14-31joint','r14-31jointc30','r15-28joint','p13joint','p14joint','d13c33joint','d13c32joint','d13c31joint'])}

More groups improved seven-bit accuracy in this cold sweep. The extra addresses increased loader pressure. At 1,727 addresses the final 8-address bank has seven legal entries. The successful compiler covers the 216 bank indices by 72 triples. The 14- and 15-group shapes have 232 and 248 banks. A pilot 14-group five-word circuit required 394 CCX on the 3+8 split and 469 on the 4+7 split. On the 15-group shape the four-index interpolation pilot required 587 CCX for J = 5 and 692 for J = 6 on 3+8. The 4+7 pilots used 508 and 606 respectively. All four pilots were checked symbolically on loader zero. The supplementary pilot15.py in the evidence archive implements this four-index fallback. Run it from work with the extracted compiler directory on PYTHONPATH after the optional sweep. No full score was assigned to these pilots. The search did not establish global optimality.

## Numerical route

1. Google's hash-checked loaders construct the shifted Hamiltonian. Symmetric orbital pairs are packed into 2,926 coordinates with off-diagonal scale √2. If P contains packed rank-one projectors and Y stacks the group matrices WᵀP, the two-body objective uses the Frobenius norm of YᵀY − M.
2. Pivoted Cholesky, orbital-profile clustering, trace rotations and positive initialization feed a graph-captured preconditioned fit. Signed refits encourage orbital localization and penalize highly sensitive rows. The final 13-group continuation used a further 4,400 and 5,400 steps before tree construction. It measured 10.479657 mHa continuously. This value is not a chemical qualification.
3. The common ordered Givens tree prioritizes large incoming amplitudes. An amplitude- and sensitivity-weighted periodic penalty attracts all angles to multiples of π/64. A whole-row bottom-up beam, compensating word pairs and signed weight updates reached 18.548472 mHa on the 33-copy integer grid before one-body correction. Spectral truncation and polar alignment on the same projectors initialized 32 and 31 copies. Only the 32-copy reduction passed.
4. The C++ one-body optimizer uses integer coordinate sweeps with reassignment, interleaved with Gauss–Newton offset updates. A rank-one rescaling in the offset direction projects the SOS gap while preserving the absorbed matrix. A smoothed column L1 continuation followed by orthant-wise L-BFGS reduces normalization. One dependent coefficient per row is eliminated to hold the one-body matrix fixed. The continuation reached λ_eff = 47.4106084, then the orthant search reached 47.3982769.
5. The denser two-check coset trials p13 and p14 failed. In the unrestricted row fit, the C++ step was deterministic integer coordinate descent with seeded sweep orders. The final three checks are exact. A Hungarian assignment separately permutes the 76 one-body rows and the 127 rows inside each group. Each row moves with its coefficients. The low parity of the indicated batch delta is fixed to a low address bit XOR a bank-dependent bit. For zero-based loader indices 7, 10 and 12 the six-slot masks are respectively 47, 63 and 63, with bit zero denoting slot zero. The assignment moved 1,622 rows and used 799 edits under exactly zero incoming amplitudes. It changed no live least significant bit (LSB). Gauge propagation and further dead-cell completion preserved each vector up to sign with a maximum component change below 9 × 10⁻¹⁶.
6. The strict build folds the sign into equality of bits 5 and 6. The sequential build instead sets bit 6 to a fixed address function in all live batches, with sign changes propagated from daughters to the root. The first circuit generates the six labels from zero, the interior circuits use them directly and the final one retains only three through the padded transition. This saves 69 CCX per pass. The original address is restored before each circuit exits.

## Loader construction

Write a = 8h + l. Before decomposition a nonlinear shear XORs a nonzero three-bit mask into l when (h₀h₁) XOR (h₁h₂) is true. The shear restores selection after use. The single missing cell of the final bank is extended by the XOR of row 1,726 with rows 0 and 1. This preserves the three affine low checks. Rank counts in the per-loader records use this extension and the transformed grid. The separate gauge diagnostic uses zero padding and can differ on the partial bank.

After subtracting the first row and column of each bit's matrix, the mixed rank is 35 for the three checked deltas and 36 elsewhere. The adapted #42 dual-plane solver uses a Walsh search to obtain an independent paired low basis with shared output fans. It needs 113 pairs on each checked loader and 116 elsewhere. Each physical product realizes two mixed terms plus low-only and high-only terms corrected by linear fan-out.

For the high controls, split indices 0 through 191 into triples (i, i+64, i+128) and 192 through 215 into (192+i, 200+i, 208+i). Form the span of the triple indicators and their two position bits t₀,t₁ with the original high address bits. Its dimension is 76 including the constant. On the labels 00, 01 and 10, every truth vector can be written as (t₀ XOR u)(t₁ XOR v) XOR w, with u, v and w constant within each triple. For target values a,b,c choose u = a XOR c, v = a XOR b and w = a XOR uv. Thus one CCX suffices per demanded high function after setup. Measure each temporary and cancel its sign using a quadratic expression in still-live wires. The compiler constructs every span, fan and schedule from the freshly computed integer table.

The following counts are physical gate counts after serialization and symbolic checking. The first four 32-copy controls use the sign fold and dead-cell completion without row relabeling. Only the last two rows received full CLI certification for this final chemical model.

| Trial | J | Loaders | Mixed pairs | High CCX | Low CCX | Total/pass | Width | Mutations rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table(['cmpj5l3','cmpj5l4','cmpj6l3','cmpj6l4','full32','best'])}

The suffix l3 means the 3+8 split and l4 the 4+7 split. For the selected 3+8 split, moving from 36 to 35 independent outputs in three deltas saved 27 CCX per pass. The 69 additional savings in the sequential circuit come from six reusable functions in eleven interior loaders and three in the last loader. The 69-gate saving falls short of the proposed additional 200–400. The 1,499 paired terms account for 2,998 high-function products, leaving 802 high setup products in best.zip. The strict setup requires 871. The 52 low-algebra products are common to both.

## Verification and reproduction

An independent binary packet interpreter reads the exact ZIP members in addition to the compiler's proof. It simulates every contractual address in both directions. Each HMR has an independent phase coefficient. Since the data operations are unconditional and measurement bits only guard sign corrections, zero coefficients prove cancellation for every measurement outcome. The arbitrary-word test adds one independent symbol per word bit and prohibits all word controls. Both final builds rejected 20 corruptions per loader, or 260 each, including deletion of a consequential phase correction.

| Build | Salt | Result | Shots | Peak RSS KiB |
|---|---|---|---:|---:|
{salts_table()}

The unmodified verifier was run in the project WSL virtual environment. Its parser lacks a thread flag. The wrapper consumes `--threads 2`, restricts CPU affinity to 0 and 1, caps math libraries at two threads, and imposes a 3 GiB virtual memory limit. Each CLI invocation used the default 64 repeats per address, without seed override. The three seeds in the run receipts are distinct per series. The default sampling is separate from the exhaustive symbolic proof. All pinned files and submission members matched before and after each series.

| Input | SHA-256 |
|---|---|
| FeMoCo76o113e.fcidump | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| FeMoCo76o113e.fixed_shifts.npz | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| full32.zip | `{cert['full32']['archive_sha256']}` |
| best.zip | `{cert['best']['archive_sha256']}` |
| source.zip | `{reb['source_sha256']}` |

The Apache-2.0 archive contains source, notices, build instructions and digests. The five prior code archive hashes are recorded in evidence.zip. No numerical artifact, circuit, external checkpoint or spaces.json was used as a start. The clean build ran from a fresh extraction of all {reb['source_entries']} source members, without access through the build scripts to earlier numerical directories. It matched **{reb['identical']} of 45** tracked payload hashes, including both complete ZIPs, 26 KMB files, both final factor archives and both proof reports. The earlier failed or exploratory trials are outside that byte comparison. Windows used one BLAS thread and the RTX 5050 Laptop GPU. The largest logged allocator reservation in the five-shape sweep was 1,497,366,528 bytes. That counter excludes driver memory. The per-process PyTorch allocator fraction was at most 0.52.

Follow README.md in source.zip. To reproduce the four additional split controls after the default build, run the commands below from work using the same Python environment with OMP, MKL and OpenBLAS limited to one thread.

```powershell
& $python -B -u ..\\compiler\\loader.py owl32 cmpj5l3 5 3 fold
& $python -B -u ..\\compiler\\loader.py owl32 cmpj5l4 5 4 fold
& $python -B -u ..\\compiler\\loader.py owl32 cmpj6l3 6 3 fold
& $python -B -u ..\\compiler\\loader.py owl32 cmpj6l4 6 4 fold
```

The evidence archive includes raw CLI receipts and RSS logs, full precision WSL measurements, the cold trial payloads, serialized proof and compilation records, the independent reader and the fresh extraction comparison. The two locally verified ZIPs are shipped separately. See SHA256SUMS.txt for the release digests. After extracting evidence.zip, run check_release.py with the release directory as its only argument to validate the manifests, receipts, KMB hashes and clean replay comparison using the Python standard library. The independent packet script in packets/ uses NumPy. Its word-control count includes conditioned phase gates, while the compiler proof separately counts controls of data instructions.
"""
    (R/'METHOD.md').write_text(text,encoding='utf-8',newline='\n')
if __name__=='__main__':write()
