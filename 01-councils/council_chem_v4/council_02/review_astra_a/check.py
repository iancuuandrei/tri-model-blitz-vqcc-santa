# SPDX-License-Identifier: Apache-2.0
r"""Blind scientific review. Run only as python -I -B ..\guard.py check.py.

No table, spectrum, or verifier is an input. Algebraic examples are synthetic.
All GF(2) ranks are exact. All reported costs are conditional accounting.
"""
import ctypes
import hashlib
import json
import os
import time
from decimal import Decimal as D, getcontext
from pathlib import Path

START = time.perf_counter()
getcontext().prec = 45
OUT = Path(__file__).resolve().parent
BASE = OUT.parent.parent
assert Path.cwd() == OUT and OUT.name == 'review_astra_a'
# The guard can clear this variable after the shell sets -1.
assert os.environ.get('CUDA_VISIBLE_DEVICES', '') in ('', '-1')
assert all(os.environ[k] == '1' for k in (
    'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
assert __debug__
FILES = ['council_02/BRIEF.md', 'RECOMBINATION_REPORT.json', 'COMPATIBILITY_GRAPH.json',
         'CONDITIONAL_FAILURES.json', 'council_01/RESULTS.md']
# 1..11 cited by the report/graph; 12 explicitly cited in D-CHEM-0019.
FILES += [f'DISCOVERY_ARCHIVE/D-CHEM-{i:04d}.json' for i in range(1, 23)]
RAW = {s: (BASE / s).read_bytes() for s in FILES}
SHA = {s: hashlib.sha256(b).hexdigest() for s, b in RAW.items()}
DOC = {s: b.decode('utf-8-sig') for s, b in RAW.items()}
data = {s: json.loads(v, parse_float=D) for s, v in DOC.items() if s.endswith('.json')}
br = {i: data[FILES[i+4]] for i in range(1, 23)}
assert all(br[i]['discovery_id'] == f'D-CHEM-{i:04d}' for i in br)
proj = {s['name'].split()[0]: s['projection']
        for s in data['RECOMBINATION_REPORT.json']['ranked_lego_stacks']}
edges = data['COMPATIBILITY_GRAPH.json']['edges']
fail = {s['failure_id']: s for s in data['CONDITIONAL_FAILURES.json']['entries']}
results = DOC['council_01/RESULTS.md']
assert '20.2556' in results and '19.9274' in results and '267,477,822.73494348' in results
assert '20.187' in fail['F-CHEM-24a']['summary'] and '0.339' in fail['F-CHEM-30']['summary']
assert '2.17e6' in str(br[21]['assumptions']) and '19.01' in br[18]['title']
assert '20.78' not in br[18]['title']  # 26/63/25 is a prompt datum, not a D18 measurement.
assert '19.6635' in str(br[11]['evidence']) and '11.2539' in str(br[11]['evidence'])
assert 'L=12' in str(br[19]['evidence']) and '41.93/18.40' in str(br[19]['counterexamples'])
assert '20-column' in str(br[16]['counterexamples'])
assert '149' in br[15]['title'] and '7th_feature_coupled_to_first_6' in br[15]['assumptions']
assert 'B0=407' in str(br[16]['evidence']) and '273,273' in str(br[20]['evidence'])


def peak_rss():
    """Windows PeakWorkingSetSize, current Python child, in bytes."""
    from ctypes import wintypes as w
    class Counters(ctypes.Structure):
        _fields_ = [('cb', w.DWORD), ('faults', w.DWORD)] + [
            (k, ctypes.c_size_t) for k in ('peak', 'current', 'qpp', 'qp', 'qnp', 'qn', 'file', 'peakfile')]
    proc = ctypes.WinDLL('kernel32', use_last_error=True).GetCurrentProcess
    proc.argtypes, proc.restype = [], w.HANDLE
    api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
    api.argtypes, api.restype = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD], w.BOOL
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not api(proc(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return c.peak


def emit(name, obj):
    assert name in ('receipt.json', 'verdict.json')
    def decimal_as_number(n):
        if not isinstance(n, D):
            raise TypeError(type(n))
        return float(n)
    out = json.dumps(obj, indent=2, ensure_ascii=False, default=decimal_as_number, allow_nan=False)
    (OUT / name).write_text(out + '\n', encoding='utf-8')
    assert json.loads((OUT / name).read_bytes())
    return hashlib.sha256((OUT / name).read_bytes()).hexdigest()


def gf2_rank(vectors):
    pivots = {}
    for value in vectors:
        while value:
            j = value.bit_length()-1
            if j not in pivots:
                pivots[j] = value
                break
            value ^= pivots[j]
    return len(pivots)


def kernel(rows, width=15):
    """Basis of the binary null space with one vector per free coordinate."""
    a = list(rows)
    pivots = []
    for j in range(width):
        k = len(pivots)
        i = next((i for i in range(k, len(a)) if (a[i] >> j) & 1), None)
        if i is None:
            continue
        a[k], a[i] = a[i], a[k]
        for t in range(len(a)):
            if t != k and (a[t] >> j) & 1:
                a[t] ^= a[k]
        pivots.append(j)
    basis = [(1 << j) | sum(((a[i] >> j) & 1) << p for i, p in enumerate(pivots))
             for j in range(width) if j not in pivots]
    assert gf2_rank(basis) == width - gf2_rank(rows)
    assert all((h & v).bit_count() % 2 == 0 for h in rows for v in basis)
    return basis


def bitmask(f):
    return sum(int(bool(f(i))) << i for i in range(16))


def evaluate(mode, v):
    return sum(v << (30*i) for i in range(16) if mode & (1 << i))


# Lane = bit index mod 5. All 15 independent checks touch more than one lane.
checks = [3 << i for i in range(14)] + [7]
assert gf2_rank(checks) == 15
assert all(len({j % 5 for j in range(15) if h & (1 << j)}) > 1 for h in checks)
msb = [1 << i for i in range(15, 30)]
intercept = 65535
full = [1 << i for i in range(1, 16)]  # basis modulo constants, zero at low address 0
x = [bitmask(lambda i: i & (1 << j)) for j in range(4)]
six = x + [x[0] & x[1], x[2] & x[3]]
seven = six + [x[0] & x[2]]
assert gf2_rank(seven + [intercept]) == 8
protected = evaluate(0xf000, (1 << 30) - 1)  # low addresses 12..15
assert (protected & evaluate(intercept, msb[0])).bit_count() == 4
safe_edit = evaluate(intercept ^ x[2], msb[0])
assert safe_edit and safe_edit & protected == 0 and safe_edit.bit_count() == 8


def code_dimensions(r, high, low):
    """One transition with fixed incoming anchor and fixed features. Constant in ker H.
    Extra unconstrained syndromes would add only constants, zero on h=4 if rows 76..79 fixed.
    """
    lsb = kernel(checks[:r])
    columns = [evaluate(f, v) for modes, basis in [(high, msb), (low, lsb)]
               for f in [intercept] + modes for v in basis]
    d = gf2_rank(columns)
    on_four = gf2_rank(v & protected for v in columns)
    assert d == 15*(1+len(high)) + (15-r)*(1+len(low))
    assert on_four == 4*(30-r)
    return {'nonconstant_bits_per_full_bank': d-(30-r), 'with_constant': d,
            'rank_on_76_79': on_four, 'allowed_edits_dimension_h4': d-on_four,
            'allowed_dimension_rows_0_75_given_76_79': 4*d + d-on_four}


modes = {}
for r in (5, 6, 8, 10):
    raw = code_dimensions(r, full, full)
    split = code_dimensions(r, seven, six)
    gap = raw['nonconstant_bits_per_full_bank'] - split['nonconstant_bits_per_full_bank']
    assert gap == 15*(15-7) + (15-r)*(15-6)
    max_union = gf2_rank(checks[:r] + checks[-r:])
    assert max_union == min(2*r, 15)
    modes[r] = {'r': r, 'm': 30-r, 'full_P_LSB': raw, 'split_7_6': split,
                'lost_nonconstant_bits_per_full_bank': gap, 'loss_MSB': 120,
                'loss_LSB': 9*(15-r), 'lost_bits_on_87_full_2body_banks': 87*gap,
                'adjacent_planted_checks_equal_remaining_low_dim': 15-r,
                'adjacent_planted_checks_max_union_remaining_low_dim': 15-max_union,
                'adjacent_max_union_rank_witness': max_union}

# Two full banks of payload CHANGE relative to the anchor. All LSB changes are zero.
# Cancel arbitrary per-bank offsets and even an arbitrary shared low-only function.
zero = [0]*16
identity = [0] + msb
def difference_rank(a, b):
    return gf2_rank((a[i] ^ b[i] ^ a[0] ^ b[0]) >> 15 for i in range(1, 16))
assert all((w & 32767) == 0 for w in zero + identity)
assert difference_rank(identity, zero) == 15
# With arbitrary shared 7 features, deleting eight entries attains rank 7.
truncated = identity[:8] + [0]*8
assert difference_rank(truncated, zero) == 7
assert sum((a ^ b).bit_count() for a, b in zip(identity, truncated)) == 8
# Any one bit edit is rank <=1 after both differences, even at the reference row.
for h in range(2):
    for i in range(16):
        for v in msb:
            z = [[0]*16, [0]*16]
            z[h][i] = v
            assert difference_rank(*z) == 1
# Exact overlap count for every placement of 12..14 locks in 14 transitions.
chains = {}
for n in (12, 13, 14):
    patterns = [f'{u:014b}' for u in range(1 << 14) if u.bit_count() == n]
    chains[n] = {'placements': len(patterns), 'min_adjacent_pairs': min(t.count('1') -
                 len([s for s in t.split('0') if s]) for t in patterns),
                 'min_longest_run': min(max(map(len, t.split('0'))) for t in patterns)}
assert chains[12]['min_adjacent_pairs'] == 9 and chains[12]['min_longest_run'] == 4

algebra = {
    'tag': 'VERIFIED', 'model': 'D7 affine GF(2) change for a fixed anchor. Constants in ker H. '
    'Full features freely fitted per bank. Split has fixed common low-address features, independent '
    'coefficients per bank. Extra rectangle coupling can remove freedom. No actual learned F or H supplied.',
    'nonconstant_dimension_formula': '15*L_MSB + (15-r)*L_LSB',
    'synthetic_F_MSB_masks': seven, 'synthetic_F_LSB_masks': six,
    'synthetic_independent_cross_lane_checks': checks, 'modes': modes,
    'mixed_h4_rows': {'one_body': list(range(64, 76)), 'two_body': list(range(76, 80)),
                      'offset_flip_touches_2body_rows': 4, 'safe_edit_1_xor_l2_touches_onebody_rows': 8},
    'mixed_general': 'dim ker(restriction) = rank(generator) - rank(generator on l=12..15). '
                     'Restriction ranks in modes refer to the displayed synthetic F, not archived F.',
    'counterexample': {'LSB_nonzero': 0, 'MSB_double_difference_rank': 15,
                       'max_rank_split': 7, 'min_MSB_bit_edits_relaxed_rank7': 8,
                       'checked_single_edit_directions': 2*16*15, 'all_zero_table_compatible_with_both': True,
                       'scope': 'Sharp for arbitrary shared rank-7, lower bound for coupled rectangles. '
                                'Fixed anchors and grouping. Not an energy bound.'},
    'locked_transitions': chains,
    'planted_only': 'At a common endpoint with both H_i x and H_j x high-only, low variations lie '
                    'in ker([H_i;H_j]). This extra restriction does not follow for residual-only parities.'
}

# The QR summaries are lower bounds at fixed dictionaries. Missing inputs stay null.
qr = {'r5_A': D('22.653'), 'r5_H': D('27.054'), 'r6_A': D('27.059'), 'r8_A': D('35.603')}
for key, value in qr.items():
    assert f'cross_lsb_{key} {value}' in str(br[19]['evidence'])
assert qr['r5_A'] == br[19]['resource_delta']['qr_span_floor_L12_cross_r5_A_mHa']
# Synthetic packed PSD with orthogonal diagonal dyads. Projection is literal coordinate selection.
# Dropping one coordinate is an exact QR projection with the remaining orthonormal columns.
energies = [D('30'), D('22.653'), D('9.134'), D('5')]
def floor_omit(i):
    retained = sum(v*v for j, v in enumerate(energies) if j != i)
    return (sum(v*v for v in energies) - retained).sqrt()
assert [floor_omit(i) for i in range(4)] == energies
floors = {'source': 'D-CHEM-0019. 12 locks, NOT 12 MSB modes. A and H are distinct.',
          'r5_A_12_lock_sweep_shape': '11/127/42', 'MSB_modes': 15,
          'shape_note': 'D19 lists a 12-lock r5_A sweep on /42. Its separate QR list does not '
                        'repeat the shape. Explicit /37 sweep points are at 2 and 6 locks.',
          'frozen_QR_mHa': {k: {'floor': v, 'gap': v-20, 'squared_gap': v*v-400}
                             for k, v in qr.items()},
          'target_shape': '11/127/37', 'target_Split_7_6_QR_mHa': None,
          'why_null': 'No shifted packed ERI or locked vectors, angles, features, assignments or tree '
                      'in the permitted documents. Frozen dictionary subspaces need not be nested.',
          'synthetic_projector_nonidentifiability': {'not_FeMoCo': True, 'diagonal_entries_mHa': energies,
              'base_omit_2': floor_omit(2), 'old_omit_1': floor_omit(1),
              'alternate_omit_3': floor_omit(3), 'alternate_omit_0': floor_omit(0)},
          'e1_f10_unrestricted_vs_locked_mHa': [D('11.2539'), D('19.6635')],
          'e1_f10_locked_margin': 20-D('19.6635'), 'r5_A_2_locks_e1_e2': [D('41.93'), D('18.40')],
          'champion_e2_margin': 20-D('19.9274'), 'champion_remaining_squared_mHa': 400-D('19.9274')**2}
edges19 = [e for e in edges if e['a'] == 'D-CHEM-0019']
assert any(e['b'] == 'D-CHEM-0011' and e['status'] == 'tested' for e in edges19)
assert all(any(e['b'] == f'D-CHEM-{i:04d}' and e['status'] == 'hypothesized' for e in edges19)
           for i in (8, 15, 16))

# Capacity sensitivity. The two #60-era observations are NOT continuous fits in this review.
references = [('28/63/24', D('19.01'), 'D-CHEM-0018 title'),
              ('26/63/25', D('20.78'), 'assignment only, not independently verified')]
def shape_metrics(s):
    R, B, C = map(int, s.split('/'))
    n, a = R*B, 76+R*B
    ranks = R*min(B, C)
    c = min(B, C)
    core = R*(B*c - c*(c-1)//2)
    one = {i >> 4 for i in range(76)}
    two = {i >> 4 for i in range(76, a)}
    assert one & two == {4}
    return {'shape': s, 'A': a, 'H16': (a+15)//16, 'full_2body_banks': a//16-5,
            'rows_2body': n, 'RB2': n*B, 'rank_cap': ranks, 'rank_X_cap': min(76, B),
            'core_dim_upper': core, 'unit_row_plus_core_dim_upper': 75*n+core,
            'effective_rank_exclusion_le_289': ranks <= 289, 'measured_kappa_values': None}

capacities = {s: shape_metrics(s) for s in ('28/63/24','26/63/25','22/63/26','28/47/28','11/127/37')}
for name in ('STACK-1A', 'STACK-2A', 'STACK-2B', 'STACK-2C'):
    p = proj[name]
    assert p['A'] == capacities[p['shape']]['A']
for s in ('22/63/26','28/47/28'):
    met = capacities[s]
    rb2 = met['RB2']
    met['empirical_sensitivity_PROJECTED'] = []
    for ref, e, source in references:
        base = capacities[ref]['RB2']
        coeff = e * base
        ec_needed = D(12)*rb2/base
        met['empirical_sensitivity_PROJECTED'].append({
            'reference': ref, 'source': source, 'reported_e2_mHa': e, 'coefficient': coeff,
            'inverse_RB2_proxy_mHa': coeff / rb2, 'drop_fraction_to_20': 1-20*rb2/coeff,
            'reference_ec_max_if_continuous_scales_to_12': ec_needed,
            'reference_q_min_under_that_model': (e**2-ec_needed**2).sqrt()})
    met.update({'D21_2170000_over_RB2_mHa': D(2170000)/rb2,
                'coeff_max_20': 20*rb2, 'coeff_max_12': 12*rb2,
                'coefficient_drop_vs_D21_to_12': 1 - D(12)*rb2/2170000,
                'measured_ec_mHa': None, 'measured_7bit_e2_mHa': None})
assert capacities['22/63/26']['RB2'] == 87318 and capacities['28/47/28']['RB2'] == 61852

# Define f_B by normalized squared singular values. F30 supplies no definition of kappa.
# Conditional on f_16=0.339 treated literally, both envelopes follow by sorted averages.
t = D('0.339')
f_bounds = {}
for b in (47, 63, 76):
    lo = t + (b-16)*(1-t)/60
    hi = min(D(1), b*t/16)
    lower_masses = [t/16]*16+[(1-t)/60]*60
    upper_masses = [t/16]*47+[1-47*t/16]+[D(0)]*28
    for vals, expected in ((lower_masses,lo), (upper_masses, hi)):
        assert len(vals) == 76 and sorted(vals, reverse=True) == vals
        assert abs(sum(vals)-1) < D('1e-40') and abs(sum(vals[:16])-t) < D('1e-40')
        assert abs(sum(vals[:b])-expected) < D('1e-40')
    f_bounds[b] = {'unconditional_min': D(b)/76, 'conditional_min': lo, 'conditional_max': hi}
# Two synthetic PSD spectra compatible with the disclosed rank-289 tail and
# rank-407 upper bound. Even the relaxed rank-only 12 mHa answer differs.
def tail_at(rank, m):
    # 289 leading values >= 20.187, then m equal positive terms and zeros.
    return D('20.187')*(D(max(m-(rank-289), 0))/m).sqrt()
synthetic_tails = {m: {r: tail_at(r, m) for r in (289, 407, 572, 784)} for m in (118, 2926-289)}
for entry in synthetic_tails.values():
    assert entry[289] == D('20.187') and entry[407] <= D('19.9274')
for r in (572, 784):
    assert synthetic_tails[118][r] < 12 < synthetic_tails[2637][r]
spectral = {
    'rank_only_synthetic_tails_mHa': synthetic_tails,
    'rank_only_scope': 'Not FeMoCo spectra. Same 289-tail norm, both compatible with the rank-407 '
                       'upper bound from #89. The supplied rank facts alone do not decide 12 mHa.',
    'definition': 'f_B(V) = sum top B squared singular values of unit Frobenius V.',
    'warning': 'F30 gives kappa16(V0)=0.339 without convention or spectrum. Conditional bounds only '
               'if that value denotes f16 and is exact. No measured f47 or f63.',
    'f_B_bounds': f_bounds,
    'fixed_target_necessary_test': 'Scaled packed K, normalized eigenvector v_k, X rank<=B. '
    'v_k^T Kfit v_k <= f_B(V_k) tr(Kfit). tr(Kfit) <= sum_{i<=r} lambda_i^+(K)+sqrt(r)*eps. '
    'Thus eps >= max(0,lambda_k-f_B*sum_{i<=r}lambda_i^+)/(1+sqrt(r)*f_B).',
    'F24a': {'excluded_through_rank': 289, 'floor_mHa': D('20.187')},
    'measured_spectrum': None,
    'negative_control_89': {'D21_universal_prediction_mHa': D(2170000)/capacities['11/127/37']['RB2'],
                            'certified_e2_mHa': D('19.9274')},
    'capacity': capacities,
    'scope': 'Neither inverse RB2 nor the DOF upper counts are error lower bounds. '
             'Reported endpoint e2 is not ec. q^2=e2^2-ec^2 is a ledger, not independence.'}

# Exact endpoint energy ledger for each disclosed arm. Distinguish the separately reported final.
waves = {}
for item in br[22]['evidence']:
    if 'curve' not in item:
        continue
    a = item['curve']
    u, v = a['240'], a['320']
    delta, room = v*v-u*u, D(400)-u*u
    assert abs(delta-a['rise_mHa2']) < D('1e-9')
    assert abs(room-a['remaining_mHa2_at_240']) < D('1e-9')
    waves[item['arm']] = {
        'e240': u, 'e320': v, 'delta_mHa2': delta, 'room_at_240_mHa2': room,
        'excess_mHa2': delta-room, 'required_cut_fraction_delta_if_e240_fixed': (delta-room)/delta,
        'max_e240_if_delta_fixed': (400-delta).sqrt()}
old, new = waves['B/protected83'], waves['B/lockR']
penalty = new['e240']**2-old['e240']**2
benefit = old['delta_mHa2']-new['delta_mHa2']
net = old['e320']**2-new['e320']**2
assert abs(benefit-penalty-net) < D('1e-38')
assert abs(benefit+br[22]['resource_delta']['change_tail_mHa2']) < D('1e-9')
assert all(record['excess_mHa2'] > 0 for record in waves.values())
# Counterexample to a guarantee from exact continuous gradients + nearest rounding.
a = D('1.55')
target = a*a
loss = lambda z: (z*z-target)**2
assert 4*a*(a*a-target) == 0 and 2-a < a-1 and loss(D(2)) > loss(D(1))
assert loss(D(2))-loss(D(1)) == 2*(1-target)*(4-1)+(4-1)**2
warm = {
    'D16': {'scope': 'cold CPU, 20 erased columns, five evaluations, 0/5 pass. '
                    'No matched warm-coupled treatment result in scope.',
             'reported_pct': D('15.53'), 'pct_using_rounded_1524_1319': D(20500)/1319,
             'cold_dictionary_floors_mHa': [211, 228], 'gradient_discrepancy': D('3.32e-10')},
    'D22_waves': waves, 'lockR_vs_protected83': {
        'penalty_through_240_mHa2': penalty, 'tail_gain_mHa2': benefit,
        'tail_gain_percent': 100*benefit/old['delta_mHa2'], 'net_gain_mHa2': net,
        'first_lock_change_mHa': new['e320']-old['e320']},
    'RESULTS_separate_endpoint': {'e1': D('16.262'), 'e2': D('20.2556'),
        'excess_mHa2': D('20.2556')**2-400, 'assigned_to_arm': None},
    'synthetic_PSD': {'model': 'loss=(x^2-1.55^2)^2, grid {1,2}', 'continuous_gradient': 0,
                      'nearest_loss': loss(D(2)), 'other_loss': loss(D(1))},
    'matched_warm_coupled_result': None,
    'test': 'For R=Kfit-K, accept actual relocked changes with delta L=2<R,dK>+||dK||^2. '
            'For Kfit=XX^T use dK=X dX^T+dX X^T+dX dX^T. Remeasure e1 separately.'}

# Conditional budgets. D16 B0 and D20 leaders are examples, not lower bounds.
budgets = {}
def budget(stack, count, cost, label):
    allowed = proj[stack]['CCX_pass']
    for_leaders = allowed-count*cost
    leaders = 15-count
    example = 407 + (leaders-1)*273
    budgets[label] = {'stack': stack, 'CCX_pass_projection': allowed, 'followers': count,
                      'CCX_per_follower': cost, 'leaders': leaders,
                      'CCX_left_for_leaders': for_leaders, 'CCX_left_after_D16_B0': for_leaders-407,
                      'CCX_with_example_leaders': count*cost+example,
                      'over_projection_with_example_leaders': count*cost+example-allowed}
for r in (5, 6, 8):
    budget('STACK-1A', 12, br[19]['resource_delta'][f'ccx_cross_lsb_r{r}_H_555'], f'1A_r{r}_H')
budget('STACK-1A', 12, 228, '1A_odd20_only_sensitivity')
for n in (12,13,14):
    budget('STACK-2B', n, br[15]['resource_delta']['ccx_L7_follower'], f'2B_{n}_locks')
assert budgets['2B_14_locks']['CCX_left_for_leaders'] == 154
assert budgets['1A_r8_H']['CCX_with_example_leaders'] == 3713
assert budgets['2B_14_locks']['CCX_with_example_leaders'] == 2493

gates = {
    'policy': 'PROJECTED. Selection thresholds for compute, not a proof of impossibility.',
    'new_shape': 'Cold, unconstrained ec <= 12 mHa before investing in locking. '
                 'At ec=12, allowance e2^2-ec^2 <= 256 mHa^2. First test the full 7-bit grid without a code.',
    'matched_experiment': 'Same cold U,W, tree, tangent fit, seed, eval budget and exact code. '
        'Compare continuous-then-project, warm-coupled and a no-code control. '
        'Start with one terminal transition then two adjacent locks. Require warm e2 <= sequential e2 '
        'and full e1,e2 <=20 before expansion. Never compare a partial grid to a complete grid.',
    'reject_frozen_dictionary': 'If QR floor >20 mHa reject fixed U and reopen angles, not W-only. '
        'Recompute projected loss and both physical errors after every final relock.',
    'full_readback': 'All 15 batches and A rows. e1,e2 <=20 mHa on same full cold 7-bit table, '
        'correct signs, zero address mismatches both ways, loader Q<=128. '
        'Use actual lambda_eff and circuit costs. Check the target score again. '
        'If applying D10, require e2 <19.95 before rescaling and recheck both errors after.'
}
findings = {
    'STACK-1A': ('REVISE', [
        'h=4 mixes 12 one-body and 4 two-body addresses. The disjoint-bank graph edge is false.',
        'D11 uncontrolled one-body headroom is not transferable. D19 A accuracy and H cost differ.',
        'odd_m20 and r=6 or 8 imply different m. 12 x 230 leaves just 760 CCX for 3 leaders.'],
        ['Constrain h4 edits to vanish at low addresses 12..15, or freeze the bank. Verify all rhos.',
         'Demonstrate the actual chosen H and m on two adjacent locks then 12. '
         'At r8 budget all three leaders together <=760, at r6 <=556.']),
    'STACK-2A': ('REVISE', [
        '572 effective rank cap clears only one exclusion. RB2=87318 predicts high endpoint error under both proxies.',
        'No supplied eigenmatrices, continuous result or 7-bit pass at this shape.'],
        ['Allow only a capacity screen first. ec<=12; coefficient ec*RB2<=1047816. '
         'Require an uncoded 7-bit pass before any long Split-L training.']),
    'STACK-2B': ('KILL', [
        'Reject the stated 207.224M combination. 12 locks are not 12 MSB modes. '
        'The r5_A 12-lock sweep on 11/127/42 does not test r8_H or Split-L on 11/127/37.',
        'An exact two-bank witness separates the codes. B14 alone does not establish a chain.',
        '14 x 149 leaves 154 CCX for B0. Neither warm recovery nor an adequate leader is demonstrated.'],
        ['Reopen only with the actual joint F,H, measured QR and a full adjacent-pair readback. '
         'Demonstrate the remaining 154 CCX leader or reprice every loader. '
         'No extra r8 controls from H if only residual parities were fitted.']),
    'STACK-2C': ('KILL', [
        'Reject a full pilot at 28/47/28. Rank cap 784 conceals per-slice rank <=47 and a smaller shared core.',
        'Inverse-RB2 estimates extrapolate below 63. Cost relief alone supplies no capacity evidence.'],
        ['Reopen on measured cold ec<=12; coefficient ec*RB2<=742224. '
         'Require a real uncoded 7-bit pass and then two adjacent coded locks. No transfer from 14/95/31.'])
}
verdict = {
    'SPDX-License-Identifier': 'Apache-2.0', 'schema': 'blind_scientific_review_v1',
    'benchmark': 'dfthcsos FeMoCo76o113e', 'scope': 'Cold FCIDUMP, ALL-GREEN, blind desk and algebra review',
    'tag': 'PROJECTED', 'meaning': 'KILL rejects the specified rollout at its quoted target, not the shape '
        'for all possible algorithms. REVISE permits only the stated smaller test.',
    'certified_source_only': {'run': 89, 'score': D('267477822.73494348'), 'rerun': False},
    'stacks': {name: {'verdict': choice, 'target_PROJECTED': proj[name], 'hidden_flaws': flaws,
                      'required_fixes_and_gates': fixes, 'joint_chemistry_verified': False}
               for name, (choice, flaws, fixes) in findings.items()},
    'common_gates': gates, 'missing_measurements': ['Split_7_6_QR', 'f47(V_k)', 'f63(V_k)',
             '22/63/26 and 28/47/28 cold ec', 'warm coupled vs sequential equal-budget control'],
    'receipt': 'receipt.json', 'report': 'REVIEW_SCIENTIFIC.md',
    'graph_corrections': [
        {'edge': ['D-CHEM-0019','D-CHEM-0011'], 'finding': 'Reject tested disjoint-bank claim at h=4.'},
        {'edge': ['D-CHEM-0019','D-CHEM-0008'], 'finding': 'QR=22.653 cannot be attributed to Split-L.'},
        {'edge': ['D-CHEM-0019','D-CHEM-0015'], 'finding': 'One B14 result cannot establish joint accuracy or the 15-loader cost.'},
        {'edge': ['D-CHEM-0019','D-CHEM-0016'], 'finding': 'No measured warm-coupled bridge to 20 mHa.'}]}
verdict_hash = emit('verdict.json', verdict)
receipt = {
    'SPDX-License-Identifier': 'Apache-2.0', 'schema': 'blind_scientific_receipt_v1',
    'benchmark': verdict['benchmark'], 'run': r'python -I -B ..\guard.py check.py',
    'scope': 'VERIFIED exact discrete identities and source arithmetic, synthetic witnesses. '
             'PROJECTED transfer, resource examples and go/no-go. No benchmark replay or certification.',
    'input_sha256_relative_to_chem_v4_council': SHA,
    'assignment_only_inputs': {'26/63/25_reported_e2_mHa': D('20.78'), 'new_shapes_ec_gate_mHa': 12},
    'check_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'verdict_sha256': verdict_hash, 'algebra': algebra, 'qr_and_e1': floors, 'spectral': spectral,
    'warm_start': warm, 'budget_examples_PROJECTED': budgets,
    'budget_scope': '407 (D16) and 273 (D20) are examples from other circuits, not lower bounds. '
                    'No new score inferred. D20 phase correction 2.5 T is not a reduction of 2.5 CCX.',
    'stack_verdicts': {k: v[0] for k, v in findings.items()}, 'common_gates': gates}
json.dumps(receipt, default=str, indent=2)
peak = peak_rss()
assert 0 < peak < 880*1024**2
receipt.update({'peak_rss_bytes': peak, 'peak_rss_MiB': peak/2**20,
                'peak_rss_source': 'Windows PeakWorkingSetSize, check.py child at final serialization',
                'runtime_seconds_before_final_write': round(time.perf_counter()-START, 6)})
print('INPUTS', len(SHA), 'RSS_bytes', peak)
print('VERDICT_SHA256', verdict_hash)
print('RECEIPT_SHA256', emit('receipt.json', receipt))
print('PASS: all deterministic review checks. No new FeMoCo measurement or certification.')
