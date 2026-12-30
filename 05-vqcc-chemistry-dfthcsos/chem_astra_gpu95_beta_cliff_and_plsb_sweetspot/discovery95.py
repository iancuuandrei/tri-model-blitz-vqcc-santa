# SPDX-License-Identifier: Apache-2.0
from ledger95 import *
z=read(HERE/'RESULTS.json')
arms=z['stage2']
a=next(v for v in arms if v['tag']=='S1_r8_12_fb2')
trials={len(v['patch']):v for v in a['trials'] if v['table_stage']=='initial'}
assert set(trials)=={0,2,4,12}
assert len({round(v['e2'],7) for v in trials.values()})==1
ev=[dict(file='synthetic/sweep.json',result='20 follower cases and four B0 fixtures with free and planted conditions across r=6 to 10. Symbolic dual replay.'),
    dict(file='gate95.json',result='15 signed endpoints with CPU vector evaluation. Matched 22-group improvements failed their 7-bit checks.'),
    dict(file=a['recovery'],result='The four releases isolate one-body changes on a fixed two-body grid.',one_body_mHa={n:v['e1'] for n,v in trials.items()},two_body_mHa=trials[0]['e2']),
    dict(file=z['independent_readback'],result='Matching fresh CPU metrics from the raw molecular input.'),
    dict(file=z['selected_proof'],result='44190 directed checks and 90/90 rejected mutations, no residual phase.')]
best=z['best_green']
if best:
    ev.append(dict(file=best['receipt'],result='Locally passing three-link continuation, above the incumbent projected score.',ccx=best['ccx'],projected_score=best['projected_score'],e1_mHa=best['e1'],e2_mHa=best['e2'],lambda_eff=best['lambda_eff']))
rec=dict(discovery_id='D-CHEM-0031',title='Two-bank residual writes can consume the planted high controls',
    source_run=HERE.name,status_tag='VERIFIED',parent_experiment_passed=z['beats_incumbent'],component='angle_compiler',
    hypothesis='Making the first two banks free costs 13 to 18 CCX per follower with either a free or a planted code.',
    mechanism='Two high-bank indicators and paired low-mode writes repair the released syndromes. A planted check bit is reusable as a high control only while it is invariant on all reachable cells. Freely varying one-body rows can remove this saving. Emit from the actual words and count the surviving high controls.',
    requires=['N=76, 11/127/37, brot=7, 1473 valid addresses','Bank size 16, five angles per packet and legal high-only sign gauge','Cross-lane rank checks supported on the three low bits per angle'],
    provides=['Five-rank compiler sweep, including fb=0 and fb=2','Full planted chains at ranks 6 and 8 with and without two-bank release','Independent sign and parity gradient comparisons','CPU replay of shared two-body words under different one-body releases'],
    incompatible_with=['Reusing a no-patch cost for a trace with varying planted check controls','Treating synthetic compiler counts as verified chemical scores'],
    relaxes_assumptions=['A mixed-difference rank need not hold on rows 0 through 31 when the residual is explicitly emitted.'],
    resource_delta=dict(unit='CCX',free_r8=[238,255],planted_r8=[230,255],free_deltas_r6_to_r10=[16,14,17,17,18],
        planted_deltas_r6_to_r10=[20,23,25,26,29],r8_chain=[3486,3851],r6_chain=[3745,4053],max_trace_width=128,z_pow=0,hmr_residual=0),
    assumptions=['The sweep uses synthetic gauge-compatible words. Physical counts require per-table replay.','The first 32 addresses are entirely one-body. The mixed bank h=4 begins at row 64.'],
    evidence=ev,counterexamples=['In the planted r=8 fixture the bank release adds 25 CCX, including lost invariant controls.','The S1 all-follower patch leaves both errors above 20 mHa.'],
    implementation_patch=['compile95.py','v8_plsb_splitL_patch.py','parity95.py','lattice95.py','recovery95.py','proof95.py','verify95.py'],
    reproduction_command='pwsh -NoProfile -File .\\audit95.ps1',
    unresolved_questions=['Can partial-bank constraints retain high controls while keeping the one-body error below 20 mHa?','Can the last 20 waves be optimized jointly over neighboring packets?'])
dump(HERE/'discovery.json',rec)
