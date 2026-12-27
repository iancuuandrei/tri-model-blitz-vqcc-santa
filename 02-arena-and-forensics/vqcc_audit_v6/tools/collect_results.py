# SPDX-License-Identifier: Apache-2.0
"""Assemble audit_results.json from the receipts, rebuild receipts and checks on disk (read-only).

usage: python collect_results.py   (run from anywhere; paths are absolute)
"""
import hashlib, json, math, re, time, zipfile
from pathlib import Path

A = Path('D:/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6')
S = Path('D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike')
OFF = Path('D:/tri-model-blitz/04-google-quantum-vqcc/data/official')
REF = {'invsqrt': 2076774.233715282, 'dqi': 24439463583672.93, 'dfthcsos': 3355599588.3155375}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def J(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def receipt(task, p, salt, source):
    d = J(p)
    if not d:
        return dict(salt=salt, source=source, file=str(p), status='MISSING')
    r = dict(salt=salt, source=source, file=str(p), status=d.get('status'), score=d.get('score'),
             shots=d.get('verified_shots'), digest=d.get('circuit_sha256') or d.get('submission_sha256'))
    for k in ('value_errors', 'phase_errors', 'toffoli_count', 'num_qubits', 'repetition_factor', 'worst_error_over_tolerance'):
        if k in d:
            r[k] = d[k]
    m = J(str(p) + '.meta.json')
    if m:
        r.update(verifier_sha256=m.get('verifier_sha256'), wall_seconds=m.get('wall_seconds'),
                 cgroup_memory_peak_gib=m.get('cgroup_memory_peak_gib'), memory_cap=m.get('memory_max'),
                 max_workers=m.get('max_workers'))
    return r


def mean(rs):
    sc = [r['score'] for r in rs if r.get('status') == 'PASS' and r.get('score') is not None]
    return (sum(sc) / len(sc), len(sc)) if sc else (None, 0)


def main():
    out = dict(audit='VQCC prize-eligibility audit v6', generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               uploaded_to_kaggle=False, reference_costs=REF,
               reference_costs_source='Google sample submission costs as verified on Kaggle (acceleratorer-vqcc exp-001); '
                                      'not recomputed locally (the 886 MB DQI sample needs ~6 GB per verifier worker).')
    # ---------------------------------------------------------------- official runtime
    rt = {}
    with zipfile.ZipFile(OFF / 'google-verifiable-quantum-circuit-compilation.zip') as z:
        for rel in ('kickmix/kickmix.so', 'verifiers/dqi/verify_submission_dqi.py',
                    'verifiers/invsqrt/verify_submission_invsqrt.py', 'verifiers/dfthcsos/verify.py'):
            rt[rel] = dict(sha256=sha(OFF / rel), byte_identical_to_competition_zip=z.read(rel) == (OFF / rel).read_bytes())
    out['official_runtime'] = rt
    # ---------------------------------------------------------------- champions
    C = {}
    q39 = S / 'invsqrt_astra_q35_clean'
    C['invsqrt_q39_62965'] = dict(
        claim='62,965.17 (3-salt), Q=39', folder=str(q39), circuit=str(q39 / 'best/output/invsqrt.kmb'),
        circuit_sha256=sha(q39 / 'best/output/invsqrt.kmb'),
        source_archive=dict(path=str(q39 / 'invsqrt_source_and_evidence.zip'), sha256=sha(q39 / 'invsqrt_source_and_evidence.zip')),
        official=[receipt('invsqrt', q39 / f'best/output/official/verify_{i}.json', s, 'builder')
                  for i, s in enumerate(['', '1', 'astra-2026-12-25'])],
        rebuild=J(A / 'clean_rebuilds/invsqrt_q35clean/rebuild_receipt.json'))
    q36 = S / 'invsqrt_astra_q36_cleanroom_sub58k'
    C['invsqrt_q36_73194'] = dict(
        claim='73,194.58 (3-salt), Q=36', folder=str(q36), circuit=str(q36 / 'output/invsqrt.kmb'),
        circuit_sha256=sha(q36 / 'output/invsqrt.kmb'),
        source_archive=dict(path=str(q36 / 'invsqrt_source.zip'), sha256=sha(q36 / 'invsqrt_source.zip')),
        official=[receipt('invsqrt', q36 / f'output/official/verify_{i}.json', s, 'builder')
                  for i, s in enumerate(['astra-36-20261225-A', 'astra-36-20261225-B', 'astra-36-20261225-C'])],
        rebuild=J(A / 'clean_rebuilds/invsqrt_q36/rebuild_receipt.json'))
    w2 = S / 'dqi_neon_infotheory_adaptive/wave2'
    C['dqi_wave2_311579'] = dict(
        claim='311.579B (3-salt), Q=889', folder=str(w2), circuit=str(w2 / 'qv2_neon_wave2_q889.kmb'),
        circuit_sha256='8f4c802824a7fbb83a2e37cb880c28451377cc7014df7dd49e0125e1233d1991',
        source_archive=dict(path=str(w2 / 'source.zip'), sha256=sha(w2 / 'source.zip')),
        official=[receipt('dqi', w2 / f'official_verify_wave2_{n}.json', s, 'builder')
                  for n, s in (('default', ''), ('draw1', 'dqi_draw_1'), ('draw2', 'dqi_draw_2'))],
        rebuild=J(A / 'clean_rebuilds/dqi_wave2/rebuild_receipt.json'))
    e = S / 'dqi_neon_elliptic_sub300b'
    aud = A / 'receipts/dqi_310896'
    C['dqi_elliptic_310896'] = dict(
        claim='310.896B (1-salt), Q=889, polarized GF(16) xform3', folder=str(e),
        circuit=str(e / 'v1_certified_310.896b/dqi_wave3_v1_q889.kmb'),
        circuit_sha256='2ce1b507b6514e9b48a4c727b4fc7963f193e63e089a3f1e10592933016699ba',
        source_archive=dict(path=None, sha256=None, note='no source archive exists for this circuit'),
        official=[receipt('dqi', aud / f'official_{lab}.json', s, 'auditor')
                  for lab, s in (('default', ''), ('fusion-proof-A', 'fusion-proof-A'), ('fusion-proof-B', 'fusion-proof-B'))],
        official_supplementary=[receipt('dqi', aud / f'official_{lab}.json', lab, 'auditor')
                                for lab in ('vqcc-audit-v6-A', 'vqcc-audit-v6-B')],
        builder_official=[receipt('dqi', e / 'v1_certified_310.896b/receipts/official-0.json', '', 'builder')],
        builder_rust_prescreen=[receipt('dqi', e / f'v1_certified_310.896b/receipts/engine-{i}.json', s, 'builder (kickmix-engine 0.6.0, not official)')
                                for i, s in enumerate(['', 'fusion-proof-A', 'fusion-proof-B'])],
        oom_attempt_3p5gib=J(aud / 'oom_attempt_3p5gib/official_default.json.meta.json'),
        xform3_polarized_check=J(A / 'evidence/xform3_polarized_check.json'),
        rebuild=J(A / 'clean_rebuilds/dqi310896/rebuild_receipt.json'))
    ch = S / 'chem_astra_break_251m_fullxor'
    for key, fam, salts_note in (('chem_winner_250866', 'winner', '3,398 CCX'), ('chem_strict_253486', 'strict', '3,467 CCX')):
        C[key] = dict(
            claim=f'{fam} family, {salts_note}', folder=str(ch), circuit=str(ch / f'{fam}.zip'), zip_sha256=sha(ch / f'{fam}.zip'),
            source_archive=dict(path=str(ch / ('source.zip' if fam == 'winner' else 'strict-source.zip')),
                                sha256=sha(ch / ('source.zip' if fam == 'winner' else 'strict-source.zip'))),
            official=[receipt('dfthcsos', ch / f'{fam}.{n}.json', s, 'builder')
                      for n, s in (('default', ''), ('fe76-source-xor-a', 'fe76-source-xor-a'), ('fe76-source-xor-b', 'fe76-source-xor-b'))],
            full_xor=J(A / f'evidence/fullxor/{fam}.json'),
            rebuild=J(A / ('clean_rebuilds/chem_solve_source_np2.5.5/rebuild_receipt.json' if fam == 'winner'
                           else 'clean_rebuilds/chem_strict_source_np2.5.5/rebuild_receipt.json')))
    C['chem_strict_253486']['rebuild_from_strict_source_zip'] = J(A / 'clean_rebuilds/chem_strict_strict-source_np2.5.5/rebuild_receipt.json')
    nq = S / 'chem_neon_qromplan_sub243m'
    C['chem_neon_254662'] = dict(
        claim='neon qromplan best, 3,498 CCX', folder=str(nq), circuit=str(nq / 'best.zip'), zip_sha256=sha(nq / 'best.zip'),
        source_archive=dict(path=str(nq / 'source.zip'), sha256=sha(nq / 'source.zip')),
        official=[receipt('dfthcsos', nq / f'best.{n}.json', s, 'builder')
                  for n, s in (('default', ''), ('fe76-neon-qromplan-a', 'fe76-neon-qromplan-a'), ('fe76-neon-qromplan-b', 'fe76-neon-qromplan-b'))],
        full_xor=J(A / 'evidence/fullxor/neon_best.json'),
        rebuild=J(A / 'clean_rebuilds/chem_neon_np2.5.5/rebuild_receipt.json'))
    # auditor-fresh official runs made by the packager or by run_official.sh (matched by digest)
    fresh = []
    for f in sorted(list((A / 'receipts/certify').glob('*.json')) + list((A / 'receipts/dqi_wave2_fresh').glob('*.json'))):
        if f.name.endswith('.meta.json'):
            continue
        d = J(f); m = J(str(f) + '.meta.json') or {}
        if d and d.get('status'):
            fresh.append((f, d, m))
    chem_digest_of = {}
    cert = J(A / 'submission_vqcc_audited.certificate.json') or {}
    if cert.get('inputs', {}).get('dfthcsos', {}).get('submission_sha256'):
        chem_digest_of['chem_winner_250866'] = cert['inputs']['dfthcsos']['submission_sha256']
    for k, v in C.items():
        dig = v.get('circuit_sha256') or chem_digest_of.get(k)
        v['auditor_fresh_official'] = [receipt(m.get('task', ''), f, m.get('salt'), 'auditor (fresh, this audit)')
                                      for f, d, m in fresh
                                      if dig and (d.get('circuit_sha256') == dig or d.get('submission_sha256') == dig)]
    for k, v in C.items():
        m, n = mean(v['official'])
        v['official_mean'] = m
        v['official_salts_passed'] = n
    LEDGER = {  # criteria: L licence, G generation/rebuild, X external inputs, O optimizer code, V verification
        'invsqrt_q39_62965': dict(L='GREEN', G='GREEN', X='GREEN', O='YELLOW', V='GREEN', overall='YELLOW',
                                  why='inherited small upstream V155 JSON tables without proven search code'),
        'invsqrt_q36_73194': dict(L='GREEN', G='GREEN', X='GREEN', O='YELLOW', V='GREEN', overall='YELLOW',
                                  why='8 vendored upstream JSON program/schedule tables without generator'),
        'dqi_wave2_311579': dict(L='YELLOW', G='YELLOW', X='GREEN', O='YELLOW', V='GREEN', overall='YELLOW',
                                 why='source.zip not self-contained (needs dqi_neon_clean_q890 bundle+kernels via absolute paths); '
                                     'inherited m4 stored witnesses; auditor rerun OOM at 6 GiB, builder receipts used'),
        'dqi_elliptic_310896': dict(L='YELLOW', G='YELLOW', X='GREEN', O='YELLOW', V='RED', overall='RED',
                                    why='310.896B is a 1-salt figure; official 3-salt mean 311.777B with 2 value errors; '
                                        'no source archive (rebuild needed a reconstructed build order)'),
        'chem_winner_250866': dict(L='GREEN', G='GREEN', X='RED', O='RED', V='GREEN', overall='RED',
                                   why='spaces.json distilled from netlist-derived plans not shipped; external angle table'),
        'chem_strict_253486': dict(L='GREEN', G='YELLOW', X='GREEN', O='RED', V='GREEN', overall='RED',
                                   why='external angle table without training code; strict-source.zip lacks erase.cc'),
        'chem_neon_254662': dict(L='RED', G='YELLOW', X='GREEN', O='RED', V='GREEN', overall='RED',
                                 why='no LICENSE/NOTICE in source.zip or folder; external angle table; certify_final.sh not relocatable'),
    }
    for k, v in LEDGER.items():
        C[k]['ledger'] = v
    C['dqi_wave2_311579']['auditor_rerun_oom_6gib'] = J(A / 'receipts/dqi_wave2_fresh/oom_attempt_6gib/official_default.json.meta.json')
    out['champions'] = C
    # chemistry numerical provenance (computed in this audit)
    out['chem_numerical_provenance'] = J(A / 'evidence/chem_npz_provenance.json')
    out['license_scan'] = J(A / 'evidence/license_scan.json')
    out['fullxor_negative_controls'] = J(A / 'evidence/fullxor/negative_controls.json')
    # ---------------------------------------------------------------- geometric means
    def gm(parts):
        r = {t: REF[t] / s for t, s in parts.items()}
        return dict(costs=parts, ratios=r, geometric_mean=math.prod(r.values()) ** (1 / 3))
    G = {}
    inv = C['invsqrt_q39_62965']['official_mean']
    d310 = C['dqi_elliptic_310896']['official_mean']
    dw2 = C['dqi_wave2_311579']['official_mean']
    best_dqi_key = min((k for k in ('dqi_elliptic_310896', 'dqi_wave2_311579') if C[k]['official_mean']),
                       key=lambda k: C[k]['official_mean'])
    G['best_overall'] = dict(components=dict(invsqrt='invsqrt_q39_62965', dqi=best_dqi_key, dfthcsos='chem_winner_250866'),
                             **gm(dict(invsqrt=inv, dqi=C[best_dqi_key]['official_mean'], dfthcsos=C['chem_winner_250866']['official_mean'])))
    for k in ('dqi_elliptic_310896', 'dqi_wave2_311579'):
        if C[k]['official_mean']:
            G[f'best_overall_with_{k}'] = gm(dict(invsqrt=inv, dqi=C[k]['official_mean'], dfthcsos=C['chem_winner_250866']['official_mean']))
    G['strict_100pct_generator_included'] = dict(
        status='UNDEFINED',
        reason='No dfthcsos artifact passes the strict criterion: all three chemistry champions load the angle_words table '
               'and Givens tree of an external public factorization (sha256 ac97465f...) whose training/optimization code is not '
               'included in any archive. A strict three-task geometric mean therefore cannot be formed from existing artifacts.')
    G['closest_to_strict_for_information_only'] = dict(
        components=dict(invsqrt='invsqrt_q39_62965', dqi='dqi_wave2_311579', dfthcsos='chem_strict_253486'),
        caveat='chemistry still RED on the numerical table; DQI and invsqrt carry YELLOW items (see ledger)',
        **gm(dict(invsqrt=inv, dqi=dw2, dfthcsos=C['chem_strict_253486']['official_mean'])))
    out['geometric_means'] = G
    cert = J(A / 'submission_vqcc_audited.certificate.json')
    out['packager_certificate'] = cert
    (A / 'audit_results.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (v.get('geometric_mean') if isinstance(v, dict) else v) for k, v in G.items()}, indent=2))


if __name__ == '__main__':
    main()
