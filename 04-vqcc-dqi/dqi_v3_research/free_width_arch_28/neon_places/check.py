# SPDX-License-Identifier: Apache-2.0
"""Static, read-only mathematical & source audit of #76 S3 width, mask debts,
postpass charges, and economics when (D, N) is supplied at 852 live qubits
instead of #76's 865 live qubits.

Clean-room Apache-2.0 audit. Uses Python standard library only (zero side-effect
imports, zero KMB/KMX reads or builds, zero generator execution).
Run only via: python -I -B ../guard.py check.py
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import zipfile

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
R28 = HERE.parent
LAB = R28.parent
SRC76 = LAB / "source76"
ZIP76 = SRC76 / "vendor" / "dqi_source.zip"

# Exact pinned files in source76/SOURCES.sha256 audited in this study
AUDITED_SOURCE_FILES = (
    "expected.json",
    "stack_core.py",
    "return_pass.py",
    "inverse20.py",
    "lift64.py",
    "leaf_schedule.py",
    "r2_early.py",
    "fused_cell.py",
    "converter.py",
    "polarized_gf16_kernels.py",
    "jet_macros.py",
    "apply_jet.py",
    "local_lower.py",
    "cache11.py",
    "audit_calls.py",
    "resources55.py",
    "sites.py",
    "post.py",
    "select76.py",
    "trace_scan.py",
    "dynamic55.py",
    "mode_scan.py",
    "phase6.py",
    "phase17_component.py",
    "retire_child.py",
    "inverse17.py",
    "reduced17.py",
    "compact19.py",
    "kernel19.py",
    "neon_kernels.py",
    "pair67.py",
    "tensor.py",
    "chart63.py",
    "stack/code/component.py",
    "stack/code/confluent_ext.py",
    "stack/code/endnode.py",
    "stack/code/npclose.py",
    "stack/code/multi_qphase.py",
    "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_stage_hook.py",
    "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py",
    "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_mask_timing.py",
    "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_pencil.py",
    "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py",
    "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_fusion.py",
    "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_pairwalk.py",
    "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_payload.py",
    "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_source.py",
    "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/fusion_hook.py",
    "stack/fixed_input/runs/20261119T035200Z-dqi-split-finish/terminal_jet_native.py",
    "stack/fixed_input/runs/20261119T035200Z-dqi-split-finish/terminal_jet_tensor.json",
    "vendor/dqi_source.zip",
)

ZIP_BASE_MODULES = {
    "v7_pipeline": "dqi_source/src/controller_work/after_v3/integration_v7/v7_pipeline.py",
    "rolling_tail": "dqi_source/src/controller_work/night_c27/controller/rolling_tail.py",
    "rolling_tail_conditional": "dqi_source/src/controller_work/night_c27/controller/rolling_tail_conditional.py",
    "direct_carry_arithmetic": "dqi_source/src/controller_work/after_c5/extractor_width/direct_carry_arithmetic.py",
    "gf24_nested_norm": "dqi_source/src/controller_work/after_c5/arithmetic_t/gf24_nested_norm.py",
    "nested_norm_inverse": "dqi_source/src/controller_work/after_c5/arithmetic_t/nested_norm_inverse.py",
    "quotient_phase62": "dqi_source/src/controller_work/after_v3/blocks/v5_cubic_phase20/quotient_phase62.py",
    "phase_inverse12": "dqi_source/src/controller_work/night_c27/arithmetic/phase_inverse12.py",
    "scalar_inverse_phase": "dqi_source/src/controller_work/work/round2/milestone152/source/scalar_inverse_phase.py",
    "narrow_field130": "dqi_source/src/controller_work/work/round2/milestone152/source/narrow_field130.py",
    "lowspace_field": "dqi_source/src/controller_work/work/round2/milestone152/source/lowspace_field.py",
    "tower_inverse": "dqi_source/src/controller_work/work/round2/milestone152/source/tower_inverse.py",
    "adaptive_gauge64": "dqi_source/src/controller_work/after_v3/k24/adaptive_gauge/adaptive_gauge64.py",
    "zero_mask_scan": "dqi_source/src/controller_work/after_v3/scan/zero_mask_scan.py",
    "transpose_handoff_outer": "dqi_source/src/controller_work/after_v3/blocks/transpose_handoff_outer.py",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_src(rel: str) -> str:
    p = SRC76 / rel
    assert p.suffix.lower() not in (".kmb", ".kmx")
    return p.read_text(encoding="utf-8")


def read_zip_texts() -> dict[str, str]:
    texts = {}
    with zipfile.ZipFile(ZIP76, "r") as zf:
        names = set(zf.namelist())
        assert not any(Path(n).suffix.lower() in (".kmb", ".kmx") for n in names)
        for key, member in ZIP_BASE_MODULES.items():
            assert member in names, f"Missing zip entry: {member}"
            texts[key] = zf.read(member).decode("utf-8")
    return texts


def parse_func(tree: ast.AST, name: str) -> ast.FunctionDef:
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert matches, f"Function {name!r} not found"
    return matches[0]


def parse_method(tree: ast.AST, cls_name: str, method_name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {cls_name}.{method_name} not found")


def func_alloc_qubits_calls(fn: ast.FunctionDef) -> list[str]:
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "alloc_qubits":
                out.append(ast.unparse(node))
    return out


# ---------------------------------------------------------------------------
# 1. Source manifest pinning & receipt consistency
# ---------------------------------------------------------------------------
def verify_manifest_and_receipts() -> dict:
    manifest_lines = [
        line.strip().split(None, 1)
        for line in (SRC76 / "SOURCES.sha256").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = {rel: digest for digest, rel in manifest_lines}
    assert len(manifest) == 559
    checked_hashes = {}
    for rel in AUDITED_SOURCE_FILES:
        assert rel in manifest, f"{rel} missing from SOURCES.sha256"
        got = sha256_file(SRC76 / rel)
        assert got == manifest[rel], f"SHA mismatch for {rel}: {got} != {manifest[rel]}"
        checked_hashes[rel] = got

    assert checked_hashes["vendor/dqi_source.zip"] == (
        "49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763"
    )
    expected = load_json(SRC76 / "expected.json")["variants"]["Full"]
    assert expected["Q"] == 889
    assert expected["raw_T"] == 326113
    assert expected["saved"] == 317
    assert expected["static_T"] == 325796
    assert expected["raw_T"] - expected["saved"] == expected["static_T"]

    s3_res = load_json(LAB / "s3_chien_s2_council_01" / "RESULTS.json")
    intake = load_json(LAB / "audit" / "intake.json")
    r24_rec = load_json(LAB / "free_width_arch_24" / "neon_compat" / "receipt.json")
    r27_res = load_json(LAB / "free_width_arch_27" / "RESULTS.json")

    assert s3_res["CERTIFIED"]["kmb_digest_archived"] == expected["sha256"]
    assert intake["CERTIFIED_from_archive"]["sha256_declared"] == expected["sha256"]
    assert r27_res["CERTIFIED"]["kmb_digest_archived"] == expected["sha256"]

    # Check terminal_jet_tensor.json pinned gate counts
    jet_t = load_json(
        SRC76 / "stack/fixed_input/runs/20261119T035200Z-dqi-split-finish/terminal_jet_tensor.json"
    )
    assert jet_t["ordinary_products"] == 99 and jet_t["derivative_terms"] == 153 and jet_t["fused"] == 252

    return dict(
        manifest_entries=len(manifest),
        audited_files_verified=len(checked_hashes),
        dqi_source_zip_sha256=checked_hashes["vendor/dqi_source.zip"],
        expected_76=expected,
        s3_council_res=s3_res,
        intake=intake,
        r24_receipt=r24_rec,
        r27_results=r27_res,
    )


# ---------------------------------------------------------------------------
# 2. AST proof: identity & removability of the 13 extra qubits (865 - 852)
# ---------------------------------------------------------------------------
def audit_13_extra_qubits(zip_texts: dict[str, str]) -> dict:
    # 2a. Prefix allocation breakdown in confluent_ext.py + endnode.py + rolling_tail.py
    ce_src = read_src("stack/code/confluent_ext.py")
    ce_tree = ast.parse(ce_src)
    emit_key_prefix = parse_func(ce_tree, "emit_key_prefix")
    emit_key_closing = parse_func(ce_tree, "emit_key_closing")
    kp_text = ast.unparse(emit_key_prefix)
    assert "len(syndromes) == 70" in kp_text
    assert "Tail.gauge_prefix(builder, carry)" in kp_text
    assert "SE.forward(builder, heads, *syndromes[66:70], carry[:12])" in kp_text
    assert "len(N) == 35 and len(D) == 36" in kp_text
    kc_text = ast.unparse(emit_key_closing)
    assert "Tail.gauge_return(builder, carry, gauge)" in kc_text

    # rolling_tail.gauge_prefix allocates exactly 1 qubit (gauge.flag)
    rt_tree = ast.parse(zip_texts["rolling_tail"])
    gp_fn = parse_func(rt_tree, "gauge_prefix")
    assert func_alloc_qubits_calls(gp_fn) == ["builder.alloc_qubits(1)"]

    # endnode.SeqEnd.forward consumes 5 words (S66..S69, carry[:12]) -> N(2), D(3) and frees all temp flags
    en_src = read_src("stack/code/endnode.py")
    en_tree = ast.parse(en_src)
    se_fwd = parse_method(en_tree, "SeqEnd", "forward")
    se_rev = parse_method(en_tree, "SeqEnd", "reverse")
    # Confirm return of SeqEnd.forward is ([d0, d1], [D0, D1, D2], R) (5 words = 60 Q)
    ret_nodes = [n for n in ast.walk(se_fwd) if isinstance(n, ast.Return)]
    assert len(ret_nodes) == 1 and isinstance(ret_nodes[0].value, ast.Tuple)
    ret_elts = [ast.unparse(e) for e in ret_nodes[0].value.elts]
    assert ret_elts == ["[d0, d1]", "[D0, D1, D2]", "R"], ret_elts
    se_rev_text = ast.unparse(se_rev)
    assert "(d0, d1, D0, D1, D2)" in se_rev_text and "(eB, nB, a, bw, dB)" in se_rev_text

    # 2b. V.emit in fusion_hook.py passes ONLY (builder, D, N) to S3 forward/return, and classical gauge to scan
    fh_src = read_src("stack/fixed_input/runs/20261118T033800Z-dqi-block-source/fusion_hook.py")
    fh_tree = ast.parse(fh_src)
    complete_fn = parse_func(fh_tree, "complete")
    comp_text = ast.unparse(complete_fn)
    assert "data = run(builder, D, N)" in comp_text
    assert "run(builder, D, N, True, data)" in comp_text
    assert "V.Adaptive.emit_scan(builder, D, N, masks, gauge" in comp_text
    assert "gauge = V.Adaptive.open_gauge(" in comp_text
    # Ensure key['carry'] and key['gauge'] are NEVER referenced in fusion_hook.complete
    assert "carry" not in comp_text and "key['gauge']" not in comp_text

    # 2c. Confirm finish_map takes only (b, D, N, reverse=False, record=None)
    efm_src = read_src("stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py")
    efm_tree = ast.parse(efm_src)
    fm_fn = parse_func(efm_tree, "finish_map")
    fm_args = [a.arg for a in fm_fn.args.args]
    assert fm_args == ["b", "D", "N", "reverse", "record"]
    # Standalone S3 test harness in emit_finish_member.py explicitly allocates 13 dummy spectator qubits
    assert "865-12*(4*n+3)" in efm_src and "sim.read_across_shots(sp)^sv" in efm_src

    # 2d. Confirm classical mask gauge (adaptive_gauge64 + mode_scan) allocates 0 qubits
    ag_tree = ast.parse(zip_texts["adaptive_gauge64"])
    for fn_name in ("open_gauge", "close_gauge", "open_transport", "compensate", "close_transport"):
        assert func_alloc_qubits_calls(parse_func(ag_tree, fn_name)) == []
    ms_tree = ast.parse(read_src("mode_scan.py"))
    assert func_alloc_qubits_calls(parse_func(ms_tree, "select")) == []
    # Confirm emit_scan allocates only ladder(10) and trace_scan allocates only acc(14)
    assert func_alloc_qubits_calls(parse_func(ag_tree, "emit_scan")) == ["builder.alloc_qubits(10)"]
    ts_tree = ast.parse(read_src("trace_scan.py"))
    ts_run = parse_func(ts_tree, "run")
    assert func_alloc_qubits_calls(ts_run) == ["b.alloc_qubits(14)"]
    d55_tree = ast.parse(read_src("dynamic55.py"))
    assert not any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "alloc_qubits"
        for n in ast.walk(d55_tree)
    )

    return dict(
        syndromes_Q=70 * 12,
        carry_total_Q=24,
        carry_lo_consumed_in_DN_Q=12,
        carry_hi_spectator_Q=12,
        tail_gauge_flag_spectator_Q=1,
        active_DN_words=36 + 35,
        active_DN_Q=71 * 12,
        spectator_Q=12 + 1,
        entry_76_Q=865,
        assert_sum_852_plus_13_eq_865=(71 * 12 + 12 + 1 == 865),
        finish_map_args=fm_args,
        s3_reads_spectators=False,
        chien_reads_spectators=False,
        open_close_gauge_qubits=0,
        chien_helpers_Q=14 + 10,
        standalone_harness_spectator_proof="emit_finish_member.py:113 creates sp of 865-12*(4*17+3)=13 opaque spectator qubits and asserts zero mutation",
        spectators_algebraically_removable=True,
    )


# ---------------------------------------------------------------------------
# 3. AST audit of EVERY hardcoded 865 / 889 / WIDTH check in S3 + Chien
# ---------------------------------------------------------------------------
def audit_source_width_dependencies(zip_texts: dict[str, str]) -> dict:
    s3_files = (
        "leaf_schedule.py",
        "stack_core.py",
        "inverse20.py",
        "return_pass.py",
        "r2_early.py",
        "lift64.py",
        "phase6.py",
        "phase17_component.py",
        "retire_child.py",
        "inverse17.py",
        "reduced17.py",
        "compact19.py",
        "kernel19.py",
        "neon_kernels.py",
        "pair67.py",
        "fused_cell.py",
        "converter.py",
        "polarized_gf16_kernels.py",
        "jet_macros.py",
        "apply_jet.py",
        "trace_scan.py",
        "dynamic55.py",
        "mode_scan.py",
        "stack/code/npclose.py",
        "stack/code/multi_qphase.py",
        "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_mask_timing.py",
        "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_pencil.py",
        "stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py",
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py",
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_pairwalk.py",
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_payload.py",
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/fusion_hook.py",
    )

    pat = re.compile(r"\b(num_allocated_qubits|WIDTH|889|865|876|877|878)\b")
    raw_hits = {}
    for rel in s3_files:
        hits = []
        for lineno, line in enumerate(read_src(rel).splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if pat.search(stripped):
                hits.append(dict(line=lineno, text=stripped))
        if hits:
            raw_hits[rel] = hits

    # Verify the exact 5 S3 runtime width/dispatch dependencies by AST + line check
    # 1) leaf_schedule.py: assert b.num_allocated_qubits == 865 (lines 12, 46, 56)
    ls_lines = [h["line"] for h in raw_hits["leaf_schedule.py"] if "865" in h["text"]]
    assert ls_lines == [12, 46, 56], ls_lines

    # 2) stack_core.py: WIDTH=889, +18<=WIDTH, +24<=WIDTH, assert 889<=WIDTH<=905, +13==WIDTH
    sc_src = read_src("stack_core.py")
    assert 'WIDTH=int(os.environ.get("WIDTH",889))' in sc_src
    assert "assert 889<=WIDTH<=905" in sc_src
    assert "if builder.num_allocated_qubits+18<=WIDTH:" in sc_src
    assert "if builder.num_allocated_qubits+13==WIDTH:" in sc_src
    assert "if b.num_allocated_qubits+24<=WIDTH:" in sc_src

    # 3) inverse20.py: hardcoded spare = 889 - b.num_allocated_qubits (ignores WIDTH!)
    i20_hits = [h for h in raw_hits["inverse20.py"] if "889" in h["text"]]
    assert len(i20_hits) == 1 and i20_hits[0]["line"] == 59
    assert "spare=889-b.num_allocated_qubits" in i20_hits[0]["text"]

    # 4) return_pass.py: hardcoded if b.num_allocated_qubits < 889 and not getattr(b,'force_tight',False)
    rp_hits = [h for h in raw_hits["return_pass.py"] if "889" in h["text"]]
    assert len(rp_hits) == 1 and rp_hits[0]["line"] == 37
    assert "b.num_allocated_qubits < 889" in rp_hits[0]["text"]

    # 5) r2_early.py: assert b.num_allocated_qubits <= 865 (benign at 852, still hardcoded)
    r2_hits = [h for h in raw_hits["r2_early.py"] if "865" in h["text"]]
    assert len(r2_hits) == 1 and r2_hits[0]["line"] == 125

    # Verify ZERO hardcoded 889/865 checks inside Chien scan modules
    for scan_mod in ("trace_scan.py", "dynamic55.py", "mode_scan.py"):
        for h in raw_hits.get(scan_mod, []):
            assert not re.search(r"\b(889|865|876|WIDTH)\b", h["text"]), (scan_mod, h)
    for zkey in ("adaptive_gauge64", "zero_mask_scan"):
        assert not re.search(r"\b(889|865|876|WIDTH)\b", zip_texts[zkey])

    # Verify whole-circuit postpass/build assertions on 889
    build_guards = {}
    for rel in ("post.py", "resources55.py", "audit_calls.py", "select76.py", "cache11.py"):
        lines = [
            dict(line=i, text=l.strip())
            for i, l in enumerate(read_src(rel).splitlines(), 1)
            if "assert" in l and "889" in l
        ]
        assert lines, rel
        build_guards[rel] = lines

    dependencies = [
        dict(
            id="DEP1_leaf_schedule_assert_865",
            file="source76/leaf_schedule.py",
            lines=[12, 46, 56],
            code="assert b.num_allocated_qubits==865",
            severity="HARD_CRASH",
            at_E852_unmodified="Raises AssertionError immediately at leaf_div entry (852 != 865).",
            fix_for_876="Replace literal 865 with entry width E (852) or relative delta check.",
            affects_algebra=False,
        ),
        dict(
            id="DEP2_stack_core_WIDTH_889",
            file="source76/stack_core.py",
            lines=[18, 104, 140, 146, 150],
            code="WIDTH=int(os.environ.get('WIDTH',889)); assert 889<=WIDTH<=905; +18<=WIDTH; +13==WIDTH",
            severity="WIDTH_OVERFLOW_PLUS_10Q",
            at_E852_unmodified=(
                "All 48 S3 inverse_twelve_deferred calls enter at live=864; 864+18=882<=889 "
                "dispatches to neon.inverse_twelve_deferred_61 (+18 helpers -> 882 Q, and +22 -> 886 Q with deferred17), "
                "overflowing 876 Q by +10 Q while saving 336 T."
            ),
            fix_for_876="Set WIDTH=876 and relax assert 889<=WIDTH<=905; change +13==WIDTH to +13<=WIDTH if targeting 877..880 Q.",
            affects_algebra=False,
        ),
        dict(
            id="DEP3_inverse20_literal_889",
            file="source76/inverse20.py",
            lines=[59],
            code="spare=889-b.num_allocated_qubits",
            severity="WIDTH_OVERFLOW_PLUS_5Q_TO_10Q",
            at_E852_unmodified=(
                "Ignores stack_core.WIDTH completely! All 72 S3 inverse_six_deferred calls see "
                "spare=889-870=19 (or 889-875=14 inside inv12_61) >= 11 and dispatch to reduced17.deferred17 "
                "(+11 helpers -> 881 Q or 886 Q), overflowing 876 Q even if WIDTH=876 is set in stack_core."
            ),
            fix_for_876="Replace literal 889 with stack_core.WIDTH (876), yielding spare=6 -> narrow19 (+6 helpers -> 876 Q).",
            affects_algebra=False,
        ),
        dict(
            id="DEP4_return_pass_pairsign_literal_889",
            file="source76/return_pass.py",
            lines=[37],
            code="if b.num_allocated_qubits < 889 and not getattr(b,'force_tight',False):",
            severity="WIDTH_OVERFLOW_PLUS_1Q",
            at_E852_unmodified=(
                "Called 16*75=1,200 times in return_pass.stream at live=E+24=876; 876<889 takes "
                "the ancilla branch tmp=alloc(1) -> 877 Q (+1 Q overflow above 876 Q, also losing "
                "600/2^24 conditional CCZ skip on len(pairs)=1)."
            ),
            fix_for_876="Replace literal 889 with stack_core.WIDTH (876) or set b.force_tight=True -> zero-ancilla _selected_parity_ccz at 876 Q.",
            affects_algebra=False,
        ),
        dict(
            id="DEP5_postpass_jet_and_build_guards",
            file="source76/jet_macros.py + apply_jet.py + r2_early.py + post.py/resources55.py/audit_calls.py/select76.py",
            lines=[125],
            code="apply_jet.py (-273 T on converter cells 1..7 in full.kmb); r2_early.py:125 assert <=865; post.py:78 assert Q==889",
            severity="POSTPASS_T_DELTA_273_AND_HARNESS_ASSERTS",
            at_E852_unmodified=(
                "Raw Python emission without apply_jet.py emits 42,194 T (+273 T) in converter. "
                "apply_jet.py expects terminal border macro i=-1 as well as converter cells 1..7 and calls post.ledger (assert Q==889). "
                "Direct Python emission of jet_macros.joint inside final_cells_fused0 recovers all -273 T at identical peak E+24=876 Q."
            ),
            fix_for_876="Inline jet_macros.joint (297 T, +24 helpers) directly in final_cells_fused0 for i=1..7; update build-harness Q assertions.",
            affects_algebra=False,
        ),
    ]
    return dict(
        dependencies=dependencies,
        chien_hardcoded_width_checks=0,
        build_harness_889_assertions=build_guards,
    )


# ---------------------------------------------------------------------------
# 4. Exact postpass attribution audit across whole #76 circuit
# ---------------------------------------------------------------------------
def audit_postpass_attribution(expected: dict, intake: dict) -> dict:
    # Extract expected raw stage totals directly from resources55.py AST
    r55_src = read_src("resources55.py")
    r55_tree = ast.parse(r55_src)
    raw_stages = None
    for node in ast.walk(r55_tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "expected" and isinstance(node.value, ast.Call):
                    raw_stages = {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    assert raw_stages == dict(
        extract=55213,
        terminal=6365,
        synthesis=27720,
        converter=42194,
        chien=44286,
        converter_return=47038,
        synthesis_return=36102,
        terminal_return=7222,
        extract_return=59973,
    )
    assert sum(raw_stages.values()) == expected["raw_T"] == 326113

    final_stages = intake["VERIFIED"]["stages_static"]
    assert sum(final_stages.values()) == expected["static_T"] == 325796

    deltas = {s: raw_stages[s] - final_stages[s] for s in raw_stages}
    assert sum(deltas.values()) == expected["saved"] == 317

    # Cross-check exact attribution in apply_jet.py, local_lower.py, cache11.py, audit_calls.py
    aj_src = read_src("apply_jet.py")
    assert "assert deltas=={'terminal':42,'converter':273}" in aj_src
    ll_src = read_src("local_lower.py")
    assert "r['stage']=='terminal_return'" in ll_src and "region='terminal_return'" in ll_src
    c11_src = read_src("cache11.py")
    assert "if s not in ('extract','extract_return'):continue" in c11_src
    ac_src = read_src("audit_calls.py")
    assert "delta={'terminal':42,'converter':273}[s]" in ac_src

    assert deltas == dict(
        extract=1,
        terminal=42,
        synthesis=0,
        converter=273,
        chien=0,
        converter_return=0,
        synthesis_return=0,
        terminal_return=0,
        extract_return=1,
    )
    return dict(
        raw_T_total=expected["raw_T"],
        final_static_T_total=expected["static_T"],
        total_postpass_saved=expected["saved"],
        raw_stages=raw_stages,
        final_stages=final_stages,
        postpass_deltas_by_stage=deltas,
        s3_postpass_breakdown=dict(
            converter_apply_jet_T=273,
            converter_cells_replaced="i=1..7 (7 cells * (336 - 297) = 273 T; cell 0 already fused)",
            converter_local_lower_T=0,
            converter_cache11_T=0,
            chien_postpass_T=0,
            converter_return_postpass_T=0,
            inlining_jet_macros_joint_eliminates_kmb_postpass=True,
            inlining_jet_macros_joint_peak_helpers=24,
        ),
    )


# ---------------------------------------------------------------------------
# 5. Symbolic Width, Gate, Charged-T, & HMR Mask-Debt Witness Engine
# ---------------------------------------------------------------------------
@dataclass
class SymDivRec:
    source: str
    target: str
    old_target_bits: int
    adjoint_bits: int
    inverse_norm_bits: int
    closed: bool = False


@dataclass
class SymProdRec:
    old_target_bits: int
    closed: bool = False


@dataclass
class SymbolicBuilder:
    entry_Q: int
    width_cap: int
    # Control flags to ablate individual hardcoded #76 behaviors
    respect_leaf_assert_865: bool = False
    inverse20_cap: int | None = None
    pairsign_cap: int | None = None
    pairsign_force_tight: bool = False
    lift64_use_le: bool = False
    inline_jet_joint: bool = True

    live: int = field(init=False)
    peak: int = field(init=False)
    stage: str = "init"
    stage_peak: dict = field(default_factory=dict)
    stage_static_T: Counter = field(default_factory=Counter)
    stage_uncond_T: Counter = field(default_factory=Counter)
    stage_cond_T: Counter = field(default_factory=Counter)
    stage_buckets: dict = field(default_factory=lambda: {"converter": Counter(), "chien": Counter(), "converter_return": Counter()})
    bucket: str = "other"
    cond_depth: int = 0
    # Exact expected saving (Fraction) from conditional classical guards
    cond_expected_saving: dict = field(default_factory=lambda: {"converter": Fraction(0), "chien": Fraction(0), "converter_return": Fraction(0)})
    # Exact active classical HMR mask bits owned by live records
    live_mask_bits: int = 0
    total_hmr_bits_emitted: Counter = field(default_factory=Counter)
    # Scalar debt dictionary matching stack_core.debt
    scalar_debt: dict = field(default_factory=dict)
    # Dispatch counters
    counts: Counter = field(default_factory=Counter)
    # Peak witness events: list of (stage, label, peak_live) reaching >= entry_Q + 24
    peak_sites: dict = field(default_factory=dict)

    def __post_init__(self):
        self.live = self.entry_Q
        self.peak = self.entry_Q
        if self.inverse20_cap is None:
            self.inverse20_cap = self.width_cap
        if self.pairsign_cap is None:
            self.pairsign_cap = self.width_cap

    def set_stage(self, name: str):
        self.stage = name
        self.stage_peak.setdefault(name, self.live)
        self.stage_peak[name] = max(self.stage_peak[name], self.live)

    def alloc_q(self, n: int, label: str = ""):
        assert n >= 0
        self.live += n
        if self.live > self.peak:
            self.peak = self.live
        self.stage_peak[self.stage] = max(self.stage_peak.get(self.stage, 0), self.live)
        if label:
            key = (self.stage, label)
            self.peak_sites[key] = max(self.peak_sites.get(key, 0), self.live)

    def free_q(self, n: int):
        assert n >= 0 and self.live >= n
        self.live -= n

    def add_T(self, n: int, *, cond_prob: Fraction | None = None):
        self.stage_static_T[self.stage] += n
        if self.stage in self.stage_buckets:
            self.stage_buckets[self.stage][self.bucket] += n
        if self.cond_depth > 0 or cond_prob is not None:
            self.stage_cond_T[self.stage] += n
            p = cond_prob if cond_prob is not None else Fraction(1)
            self.cond_expected_saving[self.stage] += Fraction(n) * (Fraction(1) - p)
        else:
            self.stage_uncond_T[self.stage] += n

    def hmr(self, bits: int):
        assert bits >= 0
        self.live_mask_bits += bits
        self.total_hmr_bits_emitted[self.stage] += bits

    def free_mask(self, bits: int):
        assert bits >= 0 and self.live_mask_bits >= bits
        self.live_mask_bits -= bits

    # --- Exact #76 primitives ---
    def inverse_six_deferred(self, keep: bool = False, direct_narrow19: bool = False):
        if direct_narrow19:
            self.alloc_q(6, "narrow19_direct_phase6")
            self.add_T(19)
            self.counts[f"{self.stage}:narrow19"] += 1
            self.free_q(3 if keep else 6)
            self.hmr(6)
            return 6
        spare = self.inverse20_cap - self.live
        assert spare >= 6, f"inverse_six_deferred needs >=6 spare, got {spare} at live={self.live}"
        if spare >= 11:
            # reduced17.deferred17: 6 (raw) + 3 (w) + 2 (temp) = 11 helpers, 6+3+8=17 T
            self.alloc_q(11, "reduced17.deferred17")
            self.add_T(17)
            self.counts[f"{self.stage}:deferred17"] += 1
            self.free_q(11)
        elif spare >= 10:
            # compact19.deferred19: 6 + 3 + 1 = 10 helpers, 6+3+10=19 T
            self.alloc_q(10, "compact19.deferred19")
            self.add_T(19)
            self.counts[f"{self.stage}:deferred19"] += 1
            self.free_q(10)
        else:
            # kernel19.narrow19: 6 helpers, 19 T
            self.alloc_q(6, "kernel19.narrow19")
            self.add_T(19)
            self.counts[f"{self.stage}:narrow19"] += 1
            self.free_q(6)
        self.hmr(6)
        return 6

    def inverse_twelve_deferred(self):
        # Exact dispatch of stack_core.py:145-153
        if self.live + 18 <= self.width_cap:
            # neon.inverse_twelve_deferred_61: alloc(6+5=11), 15 T, inverse_six_deferred, alloc(7 -> +18), 25 T
            self.counts[f"{self.stage}:inv12_wide61"] += 1
            self.alloc_q(11, "inv12_wide61.nr")
            self.add_T(15)
            cm = self.inverse_six_deferred()
            self.free_mask(cm)
            self.alloc_q(7, "inv12_wide61.target")
            self.add_T(25)
            self.hmr(12)
            self.free_q(12)
            self.free_q(6)
            return 12
        cond_lift = (
            (self.live + 13 <= self.width_cap) if self.lift64_use_le else (self.live + 13 == self.width_cap)
        )
        if cond_lift:
            # lift64.inverse12: alloc(7), 15 T, narrow19 (+6 -> +13), alloc(5 -> +12), 14+15=29 T => 63 T
            self.counts[f"{self.stage}:inv12_lift64"] += 1
            self.alloc_q(7, "lift64.mem")
            self.add_T(15)
            # lift64 imports kernel19.narrow19 directly!
            self.alloc_q(6, "lift64.narrow19")
            self.add_T(19)
            self.counts[f"{self.stage}:narrow19"] += 1
            self.free_q(6)
            self.alloc_q(5, "lift64.tmp")
            self.add_T(14 + 15)
            self.hmr(12)
            self.free_q(6)
            self.free_q(6)
            return 12
        # orig nested_norm_inverse.inverse_twelve_deferred: alloc(6), 15 T, inv6, alloc(6), 30 T
        self.counts[f"{self.stage}:inv12_orig"] += 1
        self.alloc_q(6, "inv12_orig.norm6")
        self.add_T(15)
        cm = self.inverse_six_deferred()
        self.free_mask(cm)
        self.alloc_q(6, "inv12_orig.tmp6")
        self.add_T(30)
        self.hmr(12)
        self.free_q(6)
        self.free_q(6)
        return 12

    def fresh57(self):
        # inverse17.fresh57: alloc(11), 15 T, fresh17 (+13 -> +24, 17 T, returns 6), free(6) -> +11, alloc(7) -> +18, 25 T, free(6) -> +12
        self.counts[f"{self.stage}:fresh57"] += 1
        self.alloc_q(11, "fresh57.nr")
        self.add_T(15)
        self.alloc_q(6, "fresh17.p")
        self.add_T(6)
        self.alloc_q(3, "fresh17.w")
        self.add_T(3)
        self.alloc_q(4, "fresh17.spare")
        self.add_T(8)
        self.free_q(4)
        self.free_q(3)  # p(6) kept -> live += 17
        self.free_q(6)  # free n(6) -> live += 11
        self.alloc_q(7, "fresh57.out")  # live += 18
        self.add_T(25)
        self.free_q(6)  # free z(6) -> returns inv(12)

    def mul_keep(self):
        self.alloc_q(12, "mul_keep.tmp12")
        self.add_T(42)
        self.hmr(12)
        self.free_q(12)
        return 12

    def emit_prefix24(self) -> SymProdRec:
        self.alloc_q(24, "emit_prefix24.tmp")
        self.add_T(99)
        self.hmr(24)
        self.free_q(24)
        return SymProdRec(24)

    def repay_prod24(self, rec: SymProdRec):
        assert not rec.closed
        self.free_mask(rec.old_target_bits)
        rec.closed = True

    def adjoint_consume(self) -> int:
        self.alloc_q(24, "adjoint_consume.tmp")
        self.add_T(99)
        self.hmr(24)
        self.free_q(24)
        return 24

    def inverse_norm24(self):
        self.alloc_q(12, "inverse_norm24.norm")
        self.add_T(42)
        ms = self.inverse_twelve_deferred()
        self.free_mask(ms)
        # returns norm (12 Q live)

    def consume_halves24(self) -> int:
        self.alloc_q(12, "consume_halves24.tmp")
        self.add_T(84)
        self.hmr(24)
        self.free_q(12)
        return 24

    def divide_deferred(self, src: str, tgt: str) -> SymDivRec:
        old = self.adjoint_consume()
        self.inverse_norm24()
        adj = self.consume_halves24()
        self.hmr(12)
        self.free_q(12)
        return SymDivRec(src, tgt, old, adj, 12)

    def multi_div(self, src: str, targets: list[str]) -> list[SymDivRec]:
        olds = [self.adjoint_consume() for _ in targets]
        self.inverse_norm24()
        adjs = [self.consume_halves24() for _ in targets]
        self.hmr(12)
        self.free_q(12)
        return [
            SymDivRec(src, tgt, o, a, 12 if j == 0 else 0)
            for j, (tgt, o, a) in enumerate(zip(targets, olds, adjs))
        ]

    def consume_div_no_inv(self, rec: SymDivRec):
        assert not rec.closed
        self.free_mask(rec.old_target_bits)
        self.free_mask(rec.adjoint_bits)
        rec.closed = True

    def source_return(self, rec: SymDivRec) -> tuple[SymProdRec, int]:
        new = self.emit_prefix24()
        self.consume_div_no_inv(rec)
        return new, rec.inverse_norm_bits

    def source_reentry(self, src: str, tgt: str, pending: tuple[SymProdRec, int]) -> SymDivRec:
        prev, old_inv = pending
        old = self.adjoint_consume()
        self.inverse_norm24()
        assert old_inv == 12
        self.free_mask(old_inv)
        halves = self.consume_halves24()
        self.repay_prod24(prev)
        self.hmr(12)
        self.free_q(12)
        return SymDivRec(src, tgt, old, halves, 12)

    def source_to_payloads(self, src: str, rec: SymDivRec, words: list[str]) -> tuple[SymProdRec, list[SymDivRec]]:
        prev = self.emit_prefix24()
        olds = [self.adjoint_consume() for _ in words]
        self.inverse_norm24()
        halves = [self.consume_halves24() for _ in words]
        self.consume_div_no_inv(rec)
        assert rec.inverse_norm_bits == 12
        self.free_mask(rec.inverse_norm_bits)
        self.hmr(12)
        self.free_q(12)
        debts = [
            SymDivRec(src, w, o, h, 12 if j == 0 else 0)
            for j, (w, o, h) in enumerate(zip(words, olds, halves))
        ]
        return prev, debts

    def restore_divide_body(self, src: str, rets_n: int, ret_recs: list[SymDivRec] | None,
                            tgt: str, prev_fused0: tuple[SymProdRec, int] | None = None) -> SymDivRec:
        heads = [self.emit_prefix24() for _ in range(rets_n)]
        old_r = self.adjoint_consume()
        # lift.norm_paid: alloc(12) + tmp(1), 42 T, free(1)
        self.alloc_q(12, "lift.norm_paid.z")
        self.alloc_q(1, "lift.norm_paid.tmp")
        self.add_T(42)
        self.free_q(1)
        ms = self.inverse_twelve_deferred()
        self.free_mask(ms)
        if prev_fused0 is not None:
            prev, old_inv = prev_fused0
            assert old_inv == 12
            self.free_mask(old_inv)
            adj_r = self.consume_halves24()
        else:
            adj_r = self.consume_halves24()
            assert ret_recs is not None
            for r in ret_recs:
                self.consume_div_no_inv(r)
                if r.inverse_norm_bits:
                    self.free_mask(r.inverse_norm_bits)
        # lift.emit: tmp(1), 70 T, free(1)
        self.alloc_q(1, "lift.emit.tmp")
        self.add_T(70)
        self.free_q(1)
        for h in heads:
            self.repay_prod24(h)
        if prev_fused0 is not None:
            self.repay_prod24(prev_fused0[0])
        self.hmr(12)
        self.free_q(12)
        return SymDivRec(src, tgt, old_r, adj_r, 12)

    def return_pass_stream(self, n_pairs: int, has_scalar: bool):
        self.counts[f"{self.stage}:return_pass.stream"] += 1
        entry = self.live
        self.alloc_q(12, "stream.norm")
        self.alloc_q(1, "stream.tmp")
        self.add_T(45)
        self.free_q(1)
        self.alloc_q(6, "stream.child")
        self.add_T(15)
        cm = self.inverse_six_deferred()
        self.free_mask(cm)
        for _j in range(3):
            self.alloc_q(6, "stream.z")
            self.add_T(15)
            # 25 pair_terms -> pairsign
            if self.live < self.pairsign_cap and not self.pairsign_force_tight:
                self.alloc_q(1, "stream.pairsign_nontight_tmp")
                self.add_T(25)
                self.counts[f"{self.stage}:pairsign_nontight"] += 25
                self.free_q(1)
            else:
                # tight _selected_parity_ccz: 0 ancillas, conditional on 24*n_pairs uniform mask bits != 0
                p_nz = Fraction((1 << (24 * n_pairs)) - 1, 1 << (24 * n_pairs))
                self.add_T(25, cond_prob=p_nz)
                self.counts[f"{self.stage}:pairsign_tight"] += 25
            self.free_q(6)
        self.hmr(6)  # cm
        self.free_q(6)  # child
        # Conditional active = [cm != 0]: init_norm(15 T) + phase_inverse_six(4 T, peak +6 via classical_scale)
        p6 = Fraction(63, 64)
        self.cond_depth += 1
        self.alloc_q(6, "stream.cond_old")
        self.add_T(15, cond_prob=p6)
        self.alloc_q(6, "stream.phase_inverse_six.scale")
        self.add_T(4, cond_prob=p6)
        self.free_q(6)
        self.free_q(6)
        self.cond_depth -= 1
        self.free_mask(6)  # cm
        self.free_q(12)  # norm
        assert self.live == entry

    def restore_stream_multi(self, recs: list[SymDivRec]):
        heads = [self.emit_prefix24() for _ in recs]
        has_scalar = False
        for r in recs:
            self.consume_div_no_inv(r)
            if r.inverse_norm_bits:
                assert not has_scalar
                has_scalar = True
        self.return_pass_stream(len(recs), has_scalar)
        if has_scalar:
            self.free_mask(12)
        for h in heads:
            self.repay_prod24(h)

    def npclose_body(self, earlier_old_bits: int, earlier_im_bits: int):
        # npclose.py:23-102
        self.alloc_q(24, "npclose.adj_tmp")
        self.add_T(99)
        self.hmr(24)  # old_product_mask (local, freed at end)
        self.free_q(24)
        self.alloc_q(12, "npclose.norm")
        self.add_T(42)
        self.alloc_q(12, "npclose.half_tmp")
        self.add_T(84)
        self.hmr(24)  # scaled
        self.free_q(12)
        self.alloc_q(6, "npclose.child")
        self.add_T(15)
        cm = self.inverse_six_deferred()
        self.free_mask(cm)
        self.free_mask(earlier_im_bits)
        self.alloc_q(6, "npclose.temp6")
        self.add_T(60)
        self.hmr(24)  # qm
        self.free_q(6)
        self.hmr(6)  # child_mask
        self.free_q(6)  # child
        # Step 6: c = init_norm is UNCONDITIONAL (15 T); phase_inverse_six (4 T) is CONDITIONAL on 6-bit child_mask
        self.alloc_q(6, "npclose.c")
        self.add_T(15)
        self.alloc_q(6, "npclose.phase_inverse_six.scale")
        self.add_T(4, cond_prob=Fraction(63, 64))
        self.free_q(6)
        self.free_mask(6)  # child_mask
        self.free_mask(24)  # qm
        self.free_q(6)  # c
        self.free_mask(24)  # scaled
        self.free_mask(earlier_old_bits)
        self.free_q(12)  # norm
        self.free_mask(24)  # old_product_mask

    def sequential_final_cell(self, rec_pair: tuple[SymProdRec, SymProdRec] | tuple[int, int], fused0: bool):
        # r2_early.sequential: assert b.num_allocated_qubits <= 865
        assert self.live <= 865
        mu0 = self.adjoint_consume()
        self.inverse_norm24()
        old = self.consume_halves24()
        self.hmr(12)  # im
        self.free_q(12)  # inv
        self.free_mask(mu0)
        self.add_T(99)  # A.product(a, U, V)
        self.npclose_body(old, 12)
        if fused0:
            m1, m2 = rec_pair
            self.free_mask(m1)
            self.free_mask(m2)
        else:
            rV, rU = rec_pair
            self.repay_prod24(rU)
            self.repay_prod24(rV)

    def scalar_div(self, key: str, n_targets: int, reverse: bool = False, debt_masks: list[int] | None = None):
        if not reverse:
            if self.live + 24 <= self.width_cap:
                self.fresh57()  # peak +24, exits +12
            else:
                # compact_inverse_twelve_61: peak +18, exits +12
                self.alloc_q(11, "ci61.nr")
                self.add_T(15)
                cm = self.inverse_six_deferred()
                self.free_mask(cm)
                self.alloc_q(7, "ci61.out")
                self.add_T(25)
                self.free_q(6)
            pending = self.scalar_debt.pop(key, None)
            if pending is not None:
                self.free_mask(pending)
                self.counts["charge_paid_on_reappearance"] += 1
            old = [self.mul_keep() for _ in range(n_targets)]
            self.hmr(12)
            self.free_q(12)  # inv
            self.scalar_debt[key] = 12
            self.counts["scalar_prefix"] += 1
            return old
        # reverse: mul_keep(s, w) + multi_qphase.emit
        masks = [self.mul_keep() for _ in range(n_targets)]
        for m in debt_masks:
            self.free_mask(m)
        inv_m = self.scalar_debt.pop(key)
        # multi_qphase.emit:
        # Branch 1 (seen != 0, prob 1 - 2^(-12*n_targets)): classical_scale (+12, 0 T) + quotient_phase62 (42+17=59 T, +12+9=21 Q)
        p_seen = Fraction((1 << (12 * n_targets)) - 1, 1 << (12 * n_targets))
        self.cond_depth += 1
        self.alloc_q(12, "multi_qphase.classical_scale")
        self.free_q(12)
        self.alloc_q(12, "quotient_phase62.work")
        self.add_T(42, cond_prob=p_seen)
        self.alloc_q(9, "phase17.aux")
        self.add_T(17, cond_prob=p_seen)
        self.counts[f"{self.stage}:quotient59"] += 1
        self.free_q(9)
        self.free_q(12)
        # Branch 2 (seen == 0 and inv_m != 0, prob 2^(-12*n_targets)*(1-2^-12)): phase_inverse_twelve_polynomial (27 T, +12 Q)
        p_fb = Fraction(1, 1 << (12 * n_targets)) * Fraction(4095, 4096)
        self.alloc_q(12, "phase_inverse12.work")
        self.add_T(27, cond_prob=p_fb)
        self.free_q(12)
        self.cond_depth -= 1
        self.free_mask(inv_m)
        for m in masks:
            self.free_mask(m)
        self.counts["scalar_return"] += 1
        return None

    def leaf_div(self, reverse: bool, prior):
        if self.respect_leaf_assert_865:
            assert self.live == 865, f"leaf_schedule.py:12 assert b.num_allocated_qubits==865 failed at live={self.live}"
        entry = self.live
        self.alloc_q(12, "leaf_div.s")
        self.add_T(42)  # xor_product(q0, c0, s)
        if not reverse:
            ms = self.inverse_twelve_deferred()
            self.free_mask(ms)
            masks = [self.mul_keep() for _ in range(2)]
            self.hmr(12)
            self.free_q(12)
            self.counts["scalar_prefix"] += 1
            assert self.live == entry
            return (masks, 12)
        masks, pending = prior
        current = [self.mul_keep() for _ in range(2)]
        for m in masks:
            self.free_mask(m)
        # phase6.phase(b, s, ..., inverse_mask=pending) at live = entry + 12
        self.alloc_q(6, "phase6.norm")
        self.alloc_q(1, "phase6.tmp")
        self.add_T(15)
        self.free_q(1)
        cm = self.inverse_six_deferred(keep=True, direct_narrow19=True)  # +6 -> entry+24, keeps child(3) -> entry+21
        self.free_mask(cm)
        self.alloc_q(1, "phase6.tmp2")
        self.add_T(25)
        self.free_q(1)
        self.hmr(6)
        self.free_q(6)  # norm -> entry+15
        self.alloc_q(6, "phase6.old_norm")  # entry+21
        self.add_T(15)
        self.free_mask(6)
        self.add_T(2)  # retire_child.retire
        self.free_q(3)  # child -> entry+18
        self.free_q(6)  # old -> entry+12
        for m in current:
            self.free_mask(m)
        self.free_mask(pending)
        self.hmr(12)
        self.free_mask(12)  # settle(mask_word(s))
        self.free_q(12)
        self.counts["scalar_return"] += 1
        assert self.live == entry
        return None

    def direct_cross(self, i: int, size: int = 8):
        if i + 1 == size:
            return
        k = size - i - 1
        for _row in range(2):
            self.alloc_q(24, "direct_cross.temp")
            if k >= 3:
                self.add_T(42 * (2 * k + 1))  # held_pencil.apply_row
            else:
                self.add_T(99 * k)
            self.add_T(99)  # O.A.product(q, temp, dest)
            self.hmr(24)
            self.free_q(24)
            self.free_mask(24)

    def fwalk(self, n: int, reverse: bool, prior):
        if n == 1:
            self.bucket = "centre"
            if reverse:
                self.add_T(8 * (154 + 84))
                self.leaf_div(True, prior["leaf"])
                return {}
            leaf = self.leaf_div(False, None)
            self.add_T(8 * (154 + 84))
            return dict(leaf=leaf)

        i = (17 - n) // 2
        fused0 = i == 0

        if reverse:
            self.bucket = "upper"
            if fused0:
                R = self.restore_divide_body("qw", 2, None, "rw", prev_fused0=prior["post_r"])
            else:
                R = self.restore_divide_body("qw", 2, prior["up"], "rw")
                self.repay_prod24(prior["post_r"])
        else:
            self.bucket = "ratio"
            R = self.divide_deferred("qw", "rw")

        self.bucket = "scalar_c"
        self.add_T(42 * (n - 1))

        if reverse:
            self.bucket = "ratio"
            Q = self.source_reentry("cw", "qw", prior["post_q"])
            lower = None
        else:
            self.bucket = "lower"
            Q, *lower = self.multi_div("cw", ["qw", "h0", "h1"])

        if reverse:
            self.bucket = "direct_cross"
            self.direct_cross(i, 8)
            if n != 3:
                self.bucket = "scalar_e"
                self.add_T(42 * (n - 2))
        else:
            if n - 2 >= 9:
                self.bucket = "three_rows"
                self.add_T(95 * (n - 2) + 240)
            else:
                self.bucket = "scalar_payload"
                self.add_T(2 * 42 * (n - 2))
                if n != 3:
                    self.bucket = "scalar_e"
                    self.add_T(42 * (n - 2))

        child = self.fwalk(n - 2, reverse, prior["child"] if reverse else None)

        if reverse:
            if n - 2 >= 9:
                self.bucket = "three_rows"
                self.add_T(95 * (n - 2) + 240)
            else:
                if n != 3:
                    self.bucket = "scalar_e"
                    self.add_T(42 * (n - 2))
                self.bucket = "scalar_payload"
                self.add_T(2 * 42 * (n - 2))
        else:
            if n != 3:
                self.bucket = "scalar_e"
                self.add_T(42 * (n - 2))
            self.bucket = "direct_cross"
            self.direct_cross(i, 8)

        if reverse:
            self.bucket = "lower"
            self.restore_stream_multi([Q, *prior["lower"]])
        else:
            self.bucket = "source_ratio_retire"
            post_q = self.source_return(Q)

        self.bucket = "scalar_c"
        self.add_T(42 * (n - 1))

        if reverse:
            self.bucket = "single_return"
            self.restore_stream_multi([R])
            return {}
        if fused0:
            self.bucket = "cell0"
            for idx_t in (1, 2):
                self.alloc_q(24, f"fused0.t{idx_t}")
                self.add_T(99 + 84)
                self.hmr(24)
                self.free_q(24)
            self.bucket = "source_ratio_retire"
            post_r = self.source_return(R)
            return dict(child=child, up=None, post_q=post_q, post_r=post_r, lower=lower, fused0_masks=(24, 24))
        self.bucket = "upper"
        post_r, up = self.source_to_payloads("qw", R, ["h0", "h1"])
        return dict(child=child, up=up, post_q=post_q, post_r=post_r, lower=lower)

    def run_s3_chien_s3ret(self, drop_debt_neg: bool = False) -> dict:
        # ---- Stage 1: converter (forward) ----
        self.set_stage("converter")
        self.bucket = "outer"
        border = self.scalar_div("s", 2, reverse=False)
        self.bucket = "border"
        self.add_T(1173)  # pair67._border
        core = self.fwalk(17, False, None)
        self.bucket = "border"
        self.add_T(17 * 42 + 42 + 42)  # 798 T -> total border 1971 T
        self.bucket = "outer"
        qrec = self.mul_keep()  # 42 T -> total outer 183 T
        # final_cells_fused0 forward: cells 1..7
        self.bucket = "hermite_after_jets"
        final_recs = {0: core.pop("fused0_masks")}
        for cell_i in range(1, 8):
            if self.inline_jet_joint:
                # jet_macros.joint: t=alloc(24), 99+99=198 T, hmr(24), free(24), emit_prefix24 (99 T) = 297 T
                self.alloc_q(24, "jet_macros.joint.t")
                self.add_T(198)
                self.hmr(24)
                self.free_q(24)
                tv = SymProdRec(24)
                tu = self.emit_prefix24()
                final_recs[cell_i] = (tv, tu)
            else:
                # Raw pre-jet: top_trace (84 T) + jet_prefix (alloc(24), 153 T, hmr, free + emit_prefix24 99 T) = 336 T
                self.add_T(84)
                self.alloc_q(24, "jet_prefix.temp")
                self.add_T(153)
                self.hmr(24)
                self.free_q(24)
                tv = SymProdRec(24)
                tu = self.emit_prefix24()
                final_recs[cell_i] = (tv, tu)

        assert self.live == self.entry_Q
        masks_before_scan = self.live_mask_bits
        mask_breakdown_before_scan = dict(
            scalar_debt_s=12,
            record_border=24,
            record_q=12,
            record_core_leaf=36,
            record_core_lower_8_levels=8 * 2 * 48,
            record_core_post_q_8_levels=8 * (24 + 12),
            record_core_post_r_level0=24 + 12,
            record_core_post_r_levels1to7=7 * 24,
            record_core_up_levels1to7=7 * (60 + 48),
            record_final_cell0_fused0=48,
            record_final_cells1to7=7 * 48,
        )
        assert sum(mask_breakdown_before_scan.values()) == masks_before_scan == 2484

        # ---- Stage 2: chien (trace_scan + dynamic55) ----
        self.set_stage("chien")
        self.bucket = "scan"
        self.alloc_q(14, "trace_scan.acc14")
        self.alloc_q(10, "zero_mask_scan.ladder10")
        # Dynamic controller emits 11*4026 = 44286 static T (all conditional on active[i] / close)
        self.cond_depth += 1
        self.add_T(11 * 4026)
        self.cond_depth -= 1
        self.free_q(10)
        self.free_q(14)
        assert self.live == self.entry_Q
        assert self.live_mask_bits == masks_before_scan  # Chien adds/consumes 0 S3 debts

        # ---- Stage 3: converter_return ----
        self.set_stage("converter_return")
        self.bucket = "hermite_after_jets"
        for cell_i in reversed(range(8)):
            self.sequential_final_cell(final_recs[cell_i], fused0=(cell_i == 0))
            self.add_T(84)  # top_trace
        self.bucket = "outer"
        new_q = self.scalar_div("s", 1, reverse=False)[0]
        if not drop_debt_neg:
            self.free_mask(qrec)
        self.free_mask(new_q)
        self.bucket = "border"
        self.add_T(42 + 42 + 17 * 42)
        self.fwalk(17, True, core)
        self.bucket = "border"
        self.add_T(1173)
        self.bucket = "outer"
        self.scalar_div("s", 2, reverse=True, debt_masks=border)

        assert self.live == self.entry_Q
        assert not self.scalar_debt, f"Unsettled scalar_debt: {self.scalar_debt}"
        assert self.live_mask_bits == 0, f"Unsettled HMR mask bits after return: {self.live_mask_bits}"
        assert self.counts["scalar_prefix"] == 3 and self.counts["scalar_return"] == 2
        assert self.counts["charge_paid_on_reappearance"] == 1

        conv_ret_expected_saving = self.cond_expected_saving["converter_return"]
        conv_ret_expected_charged = Fraction(self.stage_static_T["converter_return"]) - conv_ret_expected_saving

        stages = ("converter", "chien", "converter_return")
        return dict(
            entry_Q=self.entry_Q,
            width_cap=self.width_cap,
            peak_Q=self.peak,
            stage_peak_Q={st: self.stage_peak[st] for st in stages},
            static_T={st: self.stage_static_T[st] for st in stages},
            unconditional_T={st: self.stage_uncond_T.get(st, 0) for st in stages},
            conditional_T={st: self.stage_cond_T.get(st, 0) for st in stages},
            converter_buckets=dict(self.stage_buckets["converter"]),
            converter_return_buckets=dict(self.stage_buckets["converter_return"]),
            s3_pair_static_T=self.stage_static_T["converter"] + self.stage_static_T["converter_return"],
            s3_chien_static_T=(
                self.stage_static_T["converter"]
                + self.stage_static_T["chien"]
                + self.stage_static_T["converter_return"]
            ),
            converter_return_expected_saving_exact=str(conv_ret_expected_saving),
            converter_return_expected_saving_float=float(conv_ret_expected_saving),
            converter_return_expected_charged_float=float(conv_ret_expected_charged),
            masks_pending_before_scan=masks_before_scan,
            masks_breakdown_before_scan=mask_breakdown_before_scan,
            masks_pending_after_return=self.live_mask_bits,
            dispatch_counts=dict(sorted(self.counts.items())),
            peak_witness_sites=[
                dict(stage=st, site=site, peak_Q=pq, helpers=pq - self.entry_Q)
                for (st, site), pq in sorted(self.peak_sites.items())
                if pq == self.peak
            ],
        )


def run_symbolic_audit(intake: dict, s3_res: dict) -> dict:
    # 1) Exact #76 baseline (E=865, W=889, jet postpass applied)
    b76 = SymbolicBuilder(entry_Q=865, width_cap=889, respect_leaf_assert_865=True, inline_jet_joint=True)
    r76 = b76.run_s3_chien_s3ret()
    assert r76["peak_Q"] == 889
    assert r76["stage_peak_Q"] == {"converter": 889, "chien": 889, "converter_return": 889}
    assert r76["static_T"] == {"converter": 41921, "chien": 44286, "converter_return": 47038}
    assert r76["conditional_T"]["converter"] == 0
    assert r76["converter_buckets"] == intake["VERIFIED"]["S3_static"]["converter"]
    assert r76["converter_return_buckets"] == intake["VERIFIED"]["S3_static"]["converter_return"]
    assert r76["dispatch_counts"]["converter:narrow19"] * 19 == intake["VERIFIED"]["narrow19_static"]["converter"] == 456
    assert (
        r76["dispatch_counts"]["converter_return:narrow19"] * 19
        == intake["VERIFIED"]["narrow19_static"]["converter_return"]
        == 931
    )
    assert r76["dispatch_counts"]["converter_return:quotient59"] * 59 == intake["VERIFIED"]["quotient59_static"]["converter_return"] == 59

    # Cross-check analytical charged T of converter_return vs 307,200-shot #76 replay
    replay_conv_ret = s3_res["VERIFIED"]["reconstructed_means"]["converter_return"]
    analytical_conv_ret = r76["converter_return_expected_charged_float"]
    # Exact variance of single-shot saving: 8*(4^2) + 16*(19^2) Bernoulli(1/64)
    var_single = (8 * 16 + 16 * 361) * (1 / 64) * (63 / 64)
    sd_307200 = math.sqrt(var_single / 307200)
    z_score = (replay_conv_ret - analytical_conv_ret) / sd_307200
    assert abs(z_score) < 2.0, z_score

    # 2) E=852 with strict W=876 retarget (exact #76 algebra + inlined jet_macros.joint)
    b876 = SymbolicBuilder(entry_Q=852, width_cap=876, respect_leaf_assert_865=False, inline_jet_joint=True)
    r876 = b876.run_s3_chien_s3ret()
    assert r876["peak_Q"] == 876
    assert r876["stage_peak_Q"] == {"converter": 876, "chien": 876, "converter_return": 876}
    assert r876["static_T"] == r76["static_T"]
    assert r876["converter_buckets"] == r76["converter_buckets"]
    assert r876["converter_return_buckets"] == r76["converter_return_buckets"]
    assert r876["converter_return_expected_saving_exact"] == r76["converter_return_expected_saving_exact"]
    assert r876["masks_pending_before_scan"] == 2484 and r876["masks_pending_after_return"] == 0

    # 3) E=852, W=876 WITHOUT apply_jet / jet_macros.joint (raw Python emission)
    b876_raw = SymbolicBuilder(entry_Q=852, width_cap=876, inline_jet_joint=False)
    r876_raw = b876_raw.run_s3_chien_s3ret()
    assert r876_raw["peak_Q"] == 876
    assert r876_raw["static_T"]["converter"] == 42194
    assert r876_raw["static_T"]["converter"] - r876["static_T"]["converter"] == 273

    # 4) E=852 with UNMODIFIED #76 leaf_schedule assert -> MUST CRASH
    leaf_crash_caught = False
    try:
        SymbolicBuilder(entry_Q=852, width_cap=889, respect_leaf_assert_865=True).run_s3_chien_s3ret()
    except AssertionError:
        leaf_crash_caught = True
    assert leaf_crash_caught

    # 5) E=852 with ONLY leaf_schedule fixed, leaving W=889 dispatchers untouched -> overflows to 886 Q!
    b852_unmod = SymbolicBuilder(
        entry_Q=852, width_cap=889, inverse20_cap=889, pairsign_cap=889, inline_jet_joint=True
    )
    r852_unmod = b852_unmod.run_s3_chien_s3ret()
    assert r852_unmod["peak_Q"] == 886
    assert r852_unmod["stage_peak_Q"] == {"converter": 886, "chien": 876, "converter_return": 886}
    assert r852_unmod["static_T"]["converter"] == 41921 - 24 * 7 == 41753
    assert r852_unmod["static_T"]["converter_return"] == 47038 - 24 * 7 - 24 * 2 == 46822
    assert r76["s3_chien_static_T"] - r852_unmod["s3_chien_static_T"] == 384

    # 6) Ablation: E=852, stack_core WIDTH=876 fixed, but literal 889 left in inverse20 & return_pass -> 881 Q!
    b852_partial1 = SymbolicBuilder(
        entry_Q=852, width_cap=876, inverse20_cap=889, pairsign_cap=889, inline_jet_joint=True
    )
    r852_partial1 = b852_partial1.run_s3_chien_s3ret()
    assert r852_partial1["peak_Q"] == 881
    assert r852_partial1["stage_peak_Q"] == {"converter": 881, "chien": 876, "converter_return": 881}

    # 7) Ablation: E=852, stack_core & inverse20 fixed to 876, but literal 889 left in return_pass.pairsign -> 877 Q!
    b852_partial2 = SymbolicBuilder(
        entry_Q=852, width_cap=876, inverse20_cap=876, pairsign_cap=889, inline_jet_joint=True
    )
    r852_partial2 = b852_partial2.run_s3_chien_s3ret()
    assert r852_partial2["peak_Q"] == 877
    assert r852_partial2["stage_peak_Q"] == {"converter": 876, "chien": 876, "converter_return": 877}

    # 8) E=852 at W=877..881: (a) literal == in stack_core at W=880 misses lift64 (compact19 hits 880 Q, 0 T saved),
    # (b) <= fix at W=877 hits lift64 (-48 T at 877 Q), (c) W=881 adds 24 direct deferred17 (-96 T at 881 Q).
    b880_eq = SymbolicBuilder(entry_Q=852, width_cap=880, lift64_use_le=False, inline_jet_joint=True)
    r880_eq = b880_eq.run_s3_chien_s3ret()
    assert r880_eq["peak_Q"] == 880 and r880_eq["s3_chien_static_T"] == r76["s3_chien_static_T"]
    assert r880_eq["dispatch_counts"].get("converter:inv12_lift64", 0) == 0
    b880_le = SymbolicBuilder(entry_Q=852, width_cap=880, lift64_use_le=True, pairsign_force_tight=True, inline_jet_joint=True)
    r880_le = b880_le.run_s3_chien_s3ret()
    assert r880_le["peak_Q"] == 880 and r76["s3_chien_static_T"] - r880_le["s3_chien_static_T"] == 48
    # Tight 877-Q regime: W=877 gives lift64 (-48 T) at peak 877 Q (narrow19 on direct inv6, tight pairsign)!
    b877 = SymbolicBuilder(entry_Q=852, width_cap=877, lift64_use_le=True, pairsign_force_tight=True, inline_jet_joint=True)
    r877 = b877.run_s3_chien_s3ret()
    assert r877["peak_Q"] == 877
    assert r76["s3_chien_static_T"] - r877["s3_chien_static_T"] == 48
    # 881-Q regime: lift64 (-48 T) + 24 direct deferred17 (-48 T) = -96 T!
    b881 = SymbolicBuilder(entry_Q=852, width_cap=881, lift64_use_le=True, pairsign_force_tight=True, inline_jet_joint=True)
    r881 = b881.run_s3_chien_s3ret()
    assert r881["peak_Q"] == 881
    assert r76["s3_chien_static_T"] - r881["s3_chien_static_T"] == 96

    # 9) Intermediate W=882 regime (inv12_wide61+narrow19 at 882 Q + 24 direct deferred17 at 881 Q -> -288 T)
    b882 = SymbolicBuilder(entry_Q=852, width_cap=882, lift64_use_le=True, pairsign_force_tight=True, inline_jet_joint=True)
    r882 = b882.run_s3_chien_s3ret()
    assert r882["peak_Q"] == 882
    assert r76["s3_chien_static_T"] - r882["s3_chien_static_T"] == 288

    # 10) Negative control: omitting record['q'] repayment MUST be caught by mask-debt ledger
    debt_neg_caught = False
    try:
        SymbolicBuilder(entry_Q=852, width_cap=876, inline_jet_joint=True).run_s3_chien_s3ret(drop_debt_neg=True)
    except AssertionError:
        debt_neg_caught = True
    assert debt_neg_caught

    # Cross-check levels.csv exact per-level scalar/xform3/cross totals
    levels_rows = list(csv.DictReader((LAB / "audit" / "levels.csv").open(encoding="utf-8")))
    assert sum(int(r["scalar_c"]) for r in levels_rows) == 2 * 6048
    assert sum(int(r["scalar_e"]) for r in levels_rows) == 2 * 3276
    assert sum(int(r["scalar_payload"]) for r in levels_rows) == 2 * 1344
    assert sum(int(r["three_rows"]) for r in levels_rows) == 2 * 5520
    assert sum(int(r["cross_one_way"]) for r in levels_rows) == 6600

    return dict(
        baseline_76_E865_W889=r76,
        retargeted_E852_W876=r876,
        retargeted_E852_W876_pre_jet=r876_raw,
        unmodified_dispatch_E852_W889=r852_unmod,
        ablation_only_WIDTH876_E852=r852_partial1,
        ablation_only_pairsign889_E852=r852_partial2,
        regime_E852_W877_lift64=r877,
        regime_E852_W880_eq_miss_lift64=r880_eq,
        regime_E852_W881_lift64_plus_d17=r881,
        regime_E852_W882_wide61=r882,
        converter_return_charge_reconciliation=dict(
            static_T=47038,
            exact_expected_saving_fraction=r76["converter_return_expected_saving_exact"],
            exact_expected_saving_T=r76["converter_return_expected_saving_float"],
            exact_expected_charged_T=analytical_conv_ret,
            archived_76_replay_307200_mean_T=replay_conv_ret,
            single_shot_std_T=math.sqrt(var_single),
            mean_307200_std_T=sd_307200,
            z_score_replay_vs_theory=z_score,
            components=dict(
                npclose_8x_phase_inv6="8 * 4/64 = 0.500000 T",
                stream_16x_tail="16 * 19/64 = 4.750000 T",
                multi_qphase_1x_exclusive="27 + 32/2^24 + 27/2^36 = 27.0000019073 T",
                pairsign_tight_1200x="600/2^24 + 600/2^72 = 0.0000357628 T",
            ),
        ),
        negative_controls=dict(
            leaf_schedule_865_assert_crash_caught=leaf_crash_caught,
            unpaid_mask_debt_caught=debt_neg_caught,
            pairsign_literal_889_overflow_877_caught=(r852_partial2["peak_Q"] == 877),
            inverse20_literal_889_overflow_881_caught=(r852_partial1["peak_Q"] == 881),
            stack_core_WIDTH_889_overflow_886_caught=(r852_unmod["peak_Q"] == 886),
        ),
    )


# ---------------------------------------------------------------------------
# 6. Economics & R28 Score-Budget Ledger (PROJECTED, build=false, net_saving=null)
# ---------------------------------------------------------------------------
def build_economics(s3_res: dict, r27_res: dict, sym: dict) -> dict:
    cert = s3_res["CERTIFIED"]
    R0 = cert["official_score"] / (cert["Q"] ** 2 * cert["charged_T"])
    assert abs(R0 - s3_res["PROJECTED"]["R0"]) < 1e-12

    chien_replay = s3_res["VERIFIED"]["reconstructed_means"]["chien"]
    conv_fwd = 41921.0
    conv_ret_theory = sym["converter_return_charge_reconciliation"]["exact_expected_charged_T"]
    conv_ret_replay = sym["converter_return_charge_reconciliation"]["archived_76_replay_307200_mean_T"]

    # S3+Chien readout cost under each width ceiling (using #76 Chien replay mean as reference)
    s3_chien_by_regime = {
        "876": dict(
            s3_peak_Q=876,
            static_T=133245,
            expected_charged_T=conv_fwd + chien_replay + conv_ret_theory,
            replay_ref_charged_T=conv_fwd + chien_replay + conv_ret_replay,
            delta_T_vs_76_S3=0,
            note="Exact #76 algebra (inlined jet_macros.joint, retargeted WIDTH=876, tight pairsign).",
        ),
        "876_pre_jet": dict(
            s3_peak_Q=876,
            static_T=133518,
            expected_charged_T=42194.0 + chien_replay + conv_ret_theory,
            replay_ref_charged_T=42194.0 + chien_replay + conv_ret_replay,
            delta_T_vs_76_S3=+273,
            note="Without apply_jet.py / inlined jet_macros.joint (+273 T penalty).",
        ),
        "877": dict(
            s3_peak_Q=877,
            static_T=133197,
            expected_charged_T=(conv_fwd - 24) + chien_replay + (conv_ret_theory - 24),
            replay_ref_charged_T=(conv_fwd - 24) + chien_replay + (conv_ret_replay - 24),
            delta_T_vs_76_S3=-48,
            note="Enables lift64.inverse12 on 48 S3 sites (+1 Q -> 877 Q, free if global Q>=880).",
        ),
        "882": dict(
            s3_peak_Q=882,
            static_T=132957,
            expected_charged_T=(conv_fwd - 120) + chien_replay + (conv_ret_theory - 168),
            replay_ref_charged_T=(conv_fwd - 120) + chien_replay + (conv_ret_replay - 168),
            delta_T_vs_76_S3=-288,
            note="inv12_wide61+narrow19 (48 sites, -240 T) + direct deferred17 (24 sites, -48 T) at 882 Q.",
        ),
        "886": dict(
            s3_peak_Q=886,
            static_T=132861,
            expected_charged_T=(conv_fwd - 168) + chien_replay + (conv_ret_theory - 216 + 600 / (1 << 24)),
            replay_ref_charged_T=(conv_fwd - 168) + chien_replay + (conv_ret_replay - 216),
            delta_T_vs_76_S3=-384,
            note="Unmodified #76 W=889 dispatchers at E=852 (inv12_wide61+deferred17 at 886 Q).",
        ),
    }

    # Global zero-error score ceilings and remaining upstream (front-end + adapter + return) budgets
    global_budgets = {}
    for Q_glob, reg_key in ((876, "876"), (877, "877"), (880, "877"), (882, "882"), (886, "886"), (889, "886")):
        s3_T = s3_chien_by_regime[reg_key]["expected_charged_T"]
        entry = dict(
            global_Q=Q_glob,
            best_fitting_S3_regime=reg_key,
            s3_chien_charged_T=s3_T,
            one_qubit_equiv_T_at_285B=(2.0 * (285e9 / (R0 * Q_glob * Q_glob)) / Q_glob),
            targets={},
        )
        for B in (280, 285, 290):
            cap_T = (B * 1e9) / (R0 * Q_glob * Q_glob)
            entry["targets"][str(B)] = dict(
                max_total_T_exclusive=cap_T,
                max_total_T_int=math.floor(cap_T),
                remaining_for_upstream_plus_adapter_T=cap_T - s3_T,
                remaining_for_upstream_plus_adapter_int=math.floor(cap_T - s3_T),
            )
        global_budgets[str(Q_glob)] = entry

    # Cross-check 880 Q / 285 B total cap against R27 RESULTS.json (308939.0359)
    assert abs(global_budgets["880"]["targets"]["285"]["max_total_T_exclusive"] - r27_res["PROJECTED"]["scenarios"]["880"]["targets"]["285"]["exclusive_T"]) < 1e-6

    # Exact Q-vs-T penalty of expanding global peak from 876 Q to 886 Q just to gain 384 T inside S3
    cap_876_285 = global_budgets["876"]["targets"]["285"]["max_total_T_exclusive"]
    cap_886_285 = global_budgets["886"]["targets"]["285"]["max_total_T_exclusive"]
    q_loss_876_to_886_T = cap_876_285 - cap_886_285  # ~6997 T
    net_loss_expanding_to_886_T = q_loss_876_to_886_T - 384.0

    # Comparison against R27 combined_scan readout (188,559 T at 880 Q)
    r27_readout_T = r27_res["VERIFIED"]["physical"]["total_T"]
    assert r27_readout_T == 188559

    return dict(
        R0=R0,
        s3_chien_regimes_at_E852=s3_chien_by_regime,
        global_zero_error_budgets=global_budgets,
        width_vs_T_verdict=dict(
            cap_285B_at_876Q_T=cap_876_285,
            cap_285B_at_886Q_T=cap_886_285,
            qubit_penalty_876_to_886_in_T=q_loss_876_to_886_T,
            s3_wide_T_gain_876_to_886=384,
            net_T_equiv_loss_if_global_peak_rises_876_to_886=net_loss_expanding_to_886_T,
            free_gain_at_global_880Q_via_lift64_T=48,
            free_gain_at_global_889Q_via_wide61_T=384,
            delta_vs_R27_combined_scan_at_880Q_before_adapter_T=r27_readout_T - s3_chien_by_regime["877"]["expected_charged_T"],
            domain_caveat=(
                "#76 S3+Chien (~132.9k T before adapter) is ~55.7k T below R27 combined_scan (188,559 T at 880 Q) "
                "and ~88.2k T below R24 continuous (221,073 T at 889 Q), BEFORE subtracting the R28 squarefree adapter; "
                "however #76 S3 inherits 16 unguarded GF(2^24) pivot divisions whereas R24 continuous is universal."
            ),
        ),
    )


def main():
    mdata = verify_manifest_and_receipts()
    zip_texts = read_zip_texts()
    q13 = audit_13_extra_qubits(zip_texts)
    deps = audit_source_width_dependencies(zip_texts)
    post = audit_postpass_attribution(mdata["expected_76"], mdata["intake"])
    sym = run_symbolic_audit(mdata["intake"], mdata["s3_council_res"])
    econ = build_economics(mdata["s3_council_res"], mdata["r27_results"], sym)

    r24_claim = mdata["r24_receipt"]["VERIFIED"]["port_budgets_Q_le_889"]["archived_76_S3_Chien"]
    assert r24_claim["peak_Q_with_852_live"] == 876 and r24_claim["converter_fwd_static"] == 41921

    known_vs_execution = dict(
        known_by_source_and_static_proof=[
            "The 13 extra live qubits at #76 S3 entry (865 - 852) are exactly carry[12:] (12 Q) and key['gauge'].flag (1 Q); neither S3 nor Chien reads, writes, or entangles them, so they are 100% removable algebraically.",
            "Every operation in #76 S3 forward, Chien, and S3 return fits in at most +24 helpers above live entry E, giving an exact tight symbolic peak of E+24 = 876 Q across all 6 subsystems (GF(2^24) temporaries, fresh57+mul_keep, 48 inverse_twelve_deferred via orig+narrow19, 16 return_pass.stream via tight _selected_parity_ccz, leaf_div reverse phase6.phase, and Chien acc14+ladder10).",
            "876 Q is NOT realized automatically by unmodified #76 Python source at E=852: leaf_schedule.py:12,46,56 hard-crashes (assert ==865); stack_core.py WIDTH=889 overflows to 886 Q (+10 Q, saving 336 T); inverse20.py:59 literal 889 overflows to 881 Q (+5 Q); return_pass.py:37 literal 889 overflows to 877 Q (+1 Q). Retargeting all 4 sites to W=876 recovers the exact #76 algebra at exactly 876 Q.",
            "Postpass correction: of #76's 317 total postpass T savings (326,113 -> 325,796), exactly 273 T are in converter (apply_jet.py replacing Hermite cells i=1..7 with jet_macros.joint, 7*(336-297)=273 T), 0 T in chien, and 0 T in converter_return (local_lower.py ran only on terminal_return; cache11.py ran only on extract/extract_return). Raw Python emission of converter without jet_macros.joint is 42,194 T (+273 T), while inlining jet_macros.joint achieves 41,921 T at identical peak 876 Q.",
            "HMR sign-debt status: #76 S3 forward does NOT leave zero unresolved signs before the scan; it deliberately carries 2,484 classical HMR mask bits across Chien (12 in stack_core.debt[s] + 24 border + 12 q + 36 leaf + 2,016 fwalk levels 0..7 + 384 final cells 0..7). Every bit is a diagonal phase in (D, K) that commutes past diagonal Chien and is 100% settled during S3 return, leaving exactly 0 unresolved signs after return.",
            "Exact S3 static/charged accounting at E=852, W=876: converter = 41,921 static / 41,921.0 charged (0 conditional T); converter_return = 47,038 static / 47,005.749962 exact analytical expected charged T (saving 32.250038 T via 8 npclose + 16 stream + 1 multi_qphase + 1,200 tight pairsign; matches #76 307,200-shot replay 47,005.763743 within 0.80 sigma); Chien = 44,286 static (44,027 all-active), law 11*(4026-|Z|)-259+rank(H[:,Z]).",
        ],
        requires_later_execution=[
            "Physical value and phase simulation of the retargeted 876-Q S3+Chien circuit on >=100k real w_k^2 inputs in the reversed z=1/x orientation with the R28 squarefree-padded (H_h F, H_h P*) and (H_h F, H_h A*) inputs (owned by chair).",
            "Empirical measurement of inherited #76 S3 regular-path singularities (16 unguarded GF(2^24) pivot divisions s3_div1_i/s3_div2_i) under reversed orientation and the R28 squarefree padding family across official/native shot counts.",
            "Realized finite-sample charged T of Chien (dependent on final lowered KMB SHA-256 draw) and converter_return under the new circuit digest, plus classical bit-index ceiling check (highest_index < 699,050).",
            "Full upstream integration (raw moments -> D*,N* -> R28 adapter -> S3 -> Chien -> return) at global Q<=876 or Q<=880, verifying total T, zero errors, and whether any S3-side postpass (retain/andmerge/rankmerge/cache11) extracts additional savings without exceeding width cap.",
        ],
    )

    verified = dict(
        schema="free_width_arch_28/neon_places/1",
        scope=(
            "Independent static, read-only mathematical and source-code audit of the #76 S3 "
            "(converter + chien + converter_return) width, HMR sign-debt, postpass, and cost "
            "assumptions when (D, N) is supplied at 852 live qubits instead of #76's 865 live qubits."
        ),
        source_manifest=dict(
            manifest_entries=mdata["manifest_entries"],
            audited_files_verified=mdata["audited_files_verified"],
            dqi_source_zip_sha256=mdata["dqi_source_zip_sha256"],
            archived_76_sha256=mdata["expected_76"]["sha256"],
            archived_76_Q=mdata["expected_76"]["Q"],
            archived_76_raw_T=mdata["expected_76"]["raw_T"],
            archived_76_saved_T=mdata["expected_76"]["saved"],
            archived_76_static_T=mdata["expected_76"]["static_T"],
        ),
        extra_13_qubits_audit=q13,
        source_width_dependencies=deps,
        postpass_audit=post,
        symbolic_width_and_charge_witness=sym,
        r24_neon_compat_assumption_audit=dict(
            r24_claimed_peak_Q_with_852_live=r24_claim["peak_Q_with_852_live"],
            r24_claimed_converter_fwd_static=r24_claim["converter_fwd_static"],
            algebraically_true_after_retargeting=True,
            true_for_unmodified_76_source=False,
            corrections_required=[
                "Fix leaf_schedule.py:12,46,56 hard assert ==865 (otherwise AssertionError crash).",
                "Retarget stack_core.py WIDTH=876, inverse20.py:59 literal 889 -> WIDTH, and return_pass.py:37 literal 889 -> WIDTH (otherwise overflows to 886 Q / 881 Q / 877 Q).",
                "Inline jet_macros.joint into final_cells_fused0 for i=1..7 (otherwise raw Python emission costs 42,194 T instead of 41,921 T, missing -273 T from apply_jet.py).",
                "Explicitly account for the 2,484 diagonal classical HMR mask bits carried by S3 forward across Chien (0 unresolved signs only AFTER S3 return, NOT before Chien).",
            ],
        ),
        known_vs_requires_execution=known_vs_execution,
    )

    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        economics=econ,
        missing=known_vs_execution["requires_later_execution"],
    )

    receipt = dict(VERIFIED=verified, PROJECTED=projected)
    handoff = dict(
        schema="free_width_arch_28/neon_places/handoff/1",
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        verdict="CONDITIONAL_YES_WITH_5_SOURCE_RETARGETS",
        extra_13_qubits_identity="carry[12:] (12 Q) + Tail.gauge_prefix flag (1 Q)",
        extra_13_qubits_removable=True,
        s3_fits_exact_876Q_same_algebra=True,
        s3_fits_exact_876Q_unmodified_source=False,
        unmodified_E852_behavior="Hard-crashes at leaf_schedule.py:12 (assert==865); with assert removed, overflows to 886 Q (-384 T) via hardcoded 889 dispatches in stack_core.py, inverse20.py, return_pass.py.",
        s3_min_peak_Q_same_algebra=876,
        unresolved_signs_before_scan=2484,
        unresolved_signs_before_scan_commute_with_chien=True,
        unresolved_signs_after_return=0,
        s3_static_T_at_876Q_with_jet=dict(converter=41921, chien=44286, converter_return=47038, total=133245),
        s3_static_T_at_876Q_without_jet=dict(converter=42194, chien=44286, converter_return=47038, total=133518),
        postpass_s3_delta_T=dict(converter=-273, chien=0, converter_return=0, source="apply_jet.py / jet_macros.joint (7 cells * 39 T)"),
        converter_return_analytical_charged_T=sym["converter_return_charge_reconciliation"]["exact_expected_charged_T"],
        s3_chien_charged_T_at_876Q_ref=econ["s3_chien_regimes_at_E852"]["876"]["expected_charged_T"],
        s3_chien_charged_T_at_877Q_lift64_ref=econ["s3_chien_regimes_at_E852"]["877"]["expected_charged_T"],
        s3_chien_charged_T_at_886Q_wide_ref=econ["s3_chien_regimes_at_E852"]["886"]["expected_charged_T"],
        upstream_plus_adapter_room_285B_at_876Q_T=econ["global_zero_error_budgets"]["876"]["targets"]["285"]["remaining_for_upstream_plus_adapter_int"],
        upstream_plus_adapter_room_285B_at_880Q_T=econ["global_zero_error_budgets"]["880"]["targets"]["285"]["remaining_for_upstream_plus_adapter_int"],
        required_retarget_sites=[
            "leaf_schedule.py:12,46,56 (assert==865 -> entry E)",
            "stack_core.py:18,140,146,150 (WIDTH=876, relax assert>=889, +13<=WIDTH for 877..880 Q)",
            "inverse20.py:59 (literal 889 -> WIDTH)",
            "return_pass.py:37 (literal 889 -> WIDTH or force_tight=True)",
            "final_cells_fused0 (inline jet_macros.joint for i=1..7 to preserve -273 T without KMB apply_jet.py)",
        ],
        requires_later_execution=known_vs_execution["requires_later_execution"],
    )

    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (HERE / "handoff.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
    print(
        "AUDIT_OK",
        "files_verified=", mdata["audited_files_verified"],
        "peak_76=", sym["baseline_76_E865_W889"]["peak_Q"],
        "peak_876=", sym["retargeted_E852_W876"]["peak_Q"],
        "peak_unmod_E852=", sym["unmodified_dispatch_E852_W889"]["peak_Q"],
        "masks_scan=", sym["retargeted_E852_W876"]["masks_pending_before_scan"],
        "masks_ret=", sym["retargeted_E852_W876"]["masks_pending_after_return"],
        "conv_ret_z=", round(sym["converter_return_charge_reconciliation"]["z_score_replay_vs_theory"], 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
