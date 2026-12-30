import json,sys
from pathlib import Path
u=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k')
sys.path.insert(0,str(u/'work/key13/vendor'))
sys.path.insert(0,str(u/'neon'))
import invsqrt_fc_narrow as NW
import exp10c_div1_five_mdp as bellman
moves,cost=NW.narrow_path(7,3),NW.plan(7,3)[1]
emitted=NW.run_moves(7,3,moves)
mdp=bellman.solve_mdp_exact(7,3,top_is_phase=False)
result={'shape':'L=7, C=3, top is data, no withheld top phase','narrow_path':moves,'stock_plan_moves':NW.plan(7,3)[0],'stock_plan_cost':cost,'emitted_cost_before surrounding-line credits':emitted,'exact_adaptive_bellman_cost':mdp,'bellman_gap':emitted-mdp,'scope':'Same single-row XOR/AND carry graph, carry measurement and repayment model as vendored NW and exp10c. No cross-row representation, retained non-affine state, or additional live input.'}
assert cost==10.5 and emitted==10.5 and mdp==10.25 and abs(result['bellman_gap']-.25)<1e-12
Path(__file__).with_name('result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

