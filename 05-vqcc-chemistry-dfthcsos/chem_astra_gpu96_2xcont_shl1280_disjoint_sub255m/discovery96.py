# SPDX-License-Identifier: Apache-2.0
from data96 import *
r=read('RESULTS.json')
s,t=r['stage1'],r['stage2']
a,b=t['SHL320_deep'],t['SHL1280_early']
best=r['best']
d=dict(discovery_id='D-CHEM-0034',title='Deeper continuous fitting cleared the early gate before wave densification',
    source_run=D.name,status_tag='VERIFIED',parent_experiment_passed=bool(best['passes'] and best['projected_score']<265000000),
    hypothesis='On the refined 11/127/37 state, longer signed optimization plus earlier concentrated locking recovers enough variance to fit shorter, lower-rank follower islands.',
    mechanism='Continue at beta 1e-5, then choose the continuous endpoint by a matched 64-wave probe. Allocate 984 waves to the first 11182 locks and 160 to the rest. Rank completed tables on the original chemistry metric. A fixed eigenvalue assignment can carry coefficient optimization through a switch, with final unrestricted evaluation.',
    component='unified_solver',
    requires=['Pinned cold FeMoCo76o113e reference and fixed shifts','Signed 11/127/37 restart at 77000 total steps','Refined shared tree and pure M16 sign gauge','J=5 and actual symbolic traces'],
    provides=['Five-point continuous depth curve','Matched six-checkpoint CPU lock comparison','Feasible short-island loader receipts and raw reference replay'],
    incompatible_with=['Interpreting the shifted optimizer fit as raw e2','Claiming all 1144 waves were in the stiff prefix','Inferring official certification from local symbolic checks'],
    relaxes_assumptions=['Both schedules cleared 17.6. A paired difference is required to isolate the gain from the denser schedule.','A stalled joint line search can occur even on a feasible one-body grid.'],
    resource_delta=dict(extra_first_segment_steps=b[3]['steps']-a[3]['steps'],extra_total_steps=b[-1]['steps']-a[-1]['steps'],
        headroom_gain_mHa2=t['headroom_gain_mHa2'],ccx_vs_reference=best['symbolic']['ccx']-3817,projected_score_delta=-r['improvement_vs_89']),
    assumptions=['One signed continuation and one selected probe state. No seed confidence interval.','The 405-qubit shape arithmetic is fixed. The score remains projected.'],
    evidence=[dict(file='RESULTS.json',sha256=sha('RESULTS.json'),continuous_mHa=[z['e_c_mHa'] for z in s['continuous']],
        cpu_first_grid_mHa=[a[-1]['e2_mHa'],b[-1]['e2_mHa']],fit_11182=[a[3]['fit_mHa'],b[3]['fit_mHa']],after_refit_mHa=t['endgame_e2_mHa']),
        dict(file='independent_best.json',sha256=sha('independent_best.json'),submission=best['sha256'],metrics=best['official']),
        dict(file='proof_best.json',sha256=sha('proof_best.json'),**best['symbolic'])],
    counterexamples=['Both flatness probes were worse than either zero-gamma probe.',f"The denser schedule gained {t['headroom_gain_mHa2']:.6f} mHa² versus a 20 to 47 forecast.",'The 320-wave relock increased the full raw error.','The three-L12 design with four rank-22 followers passed. Extending to four L12 and three rank-22 followers missed at 21.508692 mHa in B2fourdeep.'],
    implementation_patch=['depth96.py','lock96.py','ledger96.py','project96.py','polish96.py','jointfit96.py','fixed96.py','batch96.py','replay96.py'],
    reproduction_command='Run the evidence-check block of REPRODUCE.md from this experiment directory.',
    unresolved_questions=['Does the wave gain persist at 250k to 500k steps over multiple seeds?','Can four independent L12 locks and an ordinary prefix meet both gates below 260M?'])
save('discovery.json',d)

