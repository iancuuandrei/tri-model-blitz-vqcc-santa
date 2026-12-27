#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Emit complementary fine-rotation predicates and absorb the bias using one T and a Clifford S."""
from generator import *
from fractions import Fraction
from decimal import Decimal,localcontext
M=1<<64
D=1<<61

def decimal_half_turn(units):
    with localcontext() as c:
        c.prec=82
        return format(Decimal(units%M)/Decimal(M//2),'f')

def complement(text,angles):
    lines=text.splitlines()
    check(lines[22]=='REGISTER r0 "x"','register drift')
    # q22 is a clean scratch wire at the start. S|1> gives a constant +2T.
    result=lines[:23]+['X q22','Z_POW q22 0.5','X q22']
    j=direct=0
    for line in lines[23:]:
        if not line.startswith('Z_POW '):
            result.append(line);continue
        name,q,half=line.split()
        units=Fraction(half)*(M//2)
        check(units.denominator==1,'angle not in integer phase units')
        units=int(units)%M
        if not units%(2*D):
            result.append(line);continue
        if not units%D:
            check(units==D,'unexpected direct T')
            # -T on the complementary predicate adds -T to the constant.
            value=-D; direct+=1
        else:
            value=angles[j];j+=1
            check(value%D!=0,'changed fine angle class')
        result.extend([f'X {q}',f'Z_POW {q} {decimal_half_turn(value)}',f'X {q}'])
    check(j==len(angles)==33 and direct==1,'wrong phase count')
    return '\n'.join(result)+'\n'

def generate(original,control,work,km):
    cal=json.loads((ROOT/'analysis/polished.json').read_text())
    check(cal['base']==sha(control/'invsqrt.kmx') and all(cal['flip']) and cal['direct_T_sign_flip'],'unexpected calibration input')
    check(sha(original/'invsqrt.kmb')==BASE_SHA,'upstream digest mismatch')
    dest=work/'output'
    comparator=work/'v155'
    for d in [dest,comparator,work/'analysis',work/'tmp']:d.mkdir(parents=True,exist_ok=True)
    for src,d in [(original,comparator),(control,dest)]:
        out=complement((src/'invsqrt.kmx').read_text(),cal['units'])
        (d/'invsqrt.kmx').write_text(out,encoding='ascii',newline='\n')
    circ=km.Circuit.from_file(str(dest/'invsqrt.kmx'),format='kmx')
    kmb=dest/'invsqrt.kmb'
    circ.to_file(str(kmb),format='kmb')
    check(km.Circuit.from_file(str(kmb),format='kmb')==circ,'serialization drift')
    check(circ.num_qubits==39 and len(circ)==20853,'unexpected width or length')
    rec=dict(control_sha256=sha(control/'invsqrt.kmb'),source_built_parent=BASE_SHA,engine=ENGINE_SHA,
             comparator_kmx_sha256=sha(comparator/'invsqrt.kmx'),kmb_sha256=sha(kmb),kmx_sha256=sha(dest/'invsqrt.kmx'),
             qubits=circ.num_qubits,operations=len(circ),fine_rotations=33,direct_T=1,clifford_bias_S=1,
             calibration_sha256=sha(ROOT/'analysis/polished.json'),margin=cal['margin'],
             synthesized_equivalents=cal['synthesis'],license='Apache-2.0',uploaded=False)
    (dest/'build.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec,indent=2),flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--parent-workspace',default='.')
    args.add_argument('--workspace',default='best')
    a=args.parse_args()
    base=(ROOT/a.parent_workspace).resolve()
    work=(ROOT/a.workspace).resolve()
    check(base.is_relative_to(ROOT) and work.is_relative_to(ROOT) and work!=base,'invalid workspace')
    generate(ROOT/'build/v155' if base==ROOT else base/'v155',base/'output',work,prepare())
