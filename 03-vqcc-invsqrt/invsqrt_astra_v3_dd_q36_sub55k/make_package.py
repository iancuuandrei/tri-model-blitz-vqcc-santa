from pathlib import Path
import shutil,json,hashlib,zipfile,sys,re,ast,os
import numpy as np
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
dest=ROOT/'source'
dest.mkdir(exist_ok=True)
files=set()
def save(name,data):
    to=dest/name
    to.parent.mkdir(exist_ok=True,parents=True)
    to.write_bytes(data)
    files.add(str(Path(name).as_posix()))
def copy(name):
    save(name,Path(name).read_bytes())
def module(name,trim=False):
    a=Path(name).read_text(encoding="utf-8-sig")
    if trim:a=re.split(r'''(?m)^if __name__ == ["']__main__["']:''',a)[0]
    if name=='test_main_end_m6_q36.py':
        a=a.split('# --- 2.')[0]
        a=a.replace('import invsqrt_fk_w24ret as W24','')
    if name=='synth_m7_all_progs.py':a=a.split('def main():')[0]
    if name=='synth_depth2_progs.py':a=a.split('def main():')[0]
    if name=='bench_v3_frontends.py':
        a=a.split('def solve_lp_astra(')[0]
        a=a.replace('import invsqrt_fc_g8 as F8','')
    if name=='h1_cr_q36.py':a=a.split('def _compute_q0(')[0]
    if name=='end_m7_q36.py':a=a.split('def _rot_mux_')[0] if 'def _rot_mux_' in a else a
    if name=='main_m7_q36_v2.py':a=a.split('def st_main_m7_q36_v2(')[0]
    if name=='end_m7_q36_v2.py':
        pos=a.index('def _stage1_cyclic4_undo(')
        k=a.find('\ndef ',pos+4)
        if k!=-1:a=a[:k]
    if name=='div12_cr_q36.py':a=a.split('def st_div1_cr_q36(')[0]
    if name=='run_postchain_win.py':
        a='''"""Standalone V3 cleanup used in the submitted generator."""
import sys
from compact_pass import optimize
if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--compact":raise SystemExit("use --compact in.kmx out.kmx")
    optimize(*sys.argv[2:])
'''
    if trim:
        # Keep upstream attribution and mark the adapted module. Remove obsolete performance claims in module headers.
        d=ast.parse(a)
        if ast.get_docstring(d) and name not in ('imodel.py',):
            s=a.splitlines(keepends=True)
            a=''.join(s[:d.body[0].lineno-1]+['"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""\n']+s[d.body[0].end_lineno:])
        a='# SPDX-License-Identifier: Apache-2.0\n# Local adaptation for this 36-wire generator. See NOTICE.\n'+a
    compile(a,name,'exec')
    save(name,a.encode('utf-8'))
for name in 'build_v3.py h1_bit7_q36.py davio.py davio_fit.py compact_pass.py round_pack.py verify_local.sh prove_branches.py rebuild.py generate_inputs.py v3_model.py screen_v3.py v3_fast.cpp quick.py tune_v3.py bias_v3.py choose.py fit_bit7.py synth_v3.py small_nets.py refit_pack.py imodel.py'.split():
    if name=='verify_local.sh':continue
    copy(name)
for name in 'test_main_end_m6_q36.py div12_cr_q36.py div12_dd_q36.py main_m7_q36_v2.py main_m7_q36_v3.py end_m7_q36.py end_m7_q36_v2.py end_m7_q36_v3.py h1_cr_q36.py bool_opt.py synth_xag_sat.py synth_depth2_progs.py synth_m7_all_progs.py bench_v3_frontends.py run_postchain_win.py'.split():
    module(name,True)
for sub in ['v155_src/srcM','v155_src/tools']:
    for stem in ('invsqrt_fc_arith','invsqrt_fc_gen','invsqrt_fc_kit','invsqrt_fc_g8','invsqrt_fc_narrow','invsqrt_fc_gnr','invsqrt_fw_fcpol','invsqrt_fw_c1add','invsqrt_fw_fcgen','invsqrt_fc2_patch_norm','invsqrt_fc2_lanes','r32_inv_clean_rp_game','r32_inv-clean_pebble','invsqrt_pp_sim','kmb'):
        p=Path(sub,f'{stem}.py')
        if p.is_file():copy(p)
    for p in Path(sub).glob('invsqrt_fc_narrow*.json'):copy(p)
for folder in ('nets36','netsF4'):
    for p in Path(folder).glob('*.json'):
        # F4 supplies alternate MAIN bodies only. Its shift classifiers are not used in the F5 circuit.
        if folder=='netsF4' and p.stem not in {'y3_pre16','y3_xor_y4_pre15','y4_xor_y5_pre14','y5_post14','y4_end','ret_v4','v5_xor_y5','y6_all'}:continue
        copy(p)
copy('m7_progs/main_specs.json')
for name in 'y3_pre16 y3_xor_y4_pre15 y4_xor_y5_pre14 y5_post14 y4_end ret_v4 y6_v6_0 y6_v6_1 v5_xor_y5'.split():
    copy('m7_progs/'+name+'.prog.json')
copy('fixed_cost_audit.py')
copy('BUDGET.md')
for name in ['refit_32.json','choice_5_6_6_0_2_mid_0_32.json','split_g2_h6_r32_m1.json','LICENSE','NOTICE','METHOD.md','requirements.txt','check_outcome_parts.py']:
    if Path(name).is_file():copy(name)
P=np.load('frontend_5.npz')['P']
save('legal_p.bin',np.packbits(np.bincount(P+(1<<18),minlength=1<<19)>0,bitorder='little').tobytes())
save('expected.sha256',(digest('invsqrt.kmb')+'  invsqrt.kmb\n').encode())
save('SOURCES.sha256',''.join(digest(dest/name)+'  '+name+'\n' for name in sorted(files)).encode())
with zipfile.ZipFile('source.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for name in sorted(files):
        info=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,(dest/name).read_bytes())
print(len(files),'files',Path('source.zip').stat().st_size,digest('source.zip'))
