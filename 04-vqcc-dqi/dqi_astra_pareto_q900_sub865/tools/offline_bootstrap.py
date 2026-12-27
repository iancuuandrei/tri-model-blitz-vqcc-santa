# SPDX-License-Identifier: Apache-2.0
# Adapted from Syed Asad Ali's v12 integrated_pipeline and v7_pipeline sources.
# Copyright 2026 Syed Asad Ali. See NOTICE for credits.
"""Offline generator for the pinned arithmetic modules.

The generation input consists entirely of source. The upstream archival
release path also checks inventory entries for the original Linux extension
and Google verifier. Those files are never imported or staged on this path.
Supply -Official for the independent original inventory checks.
"""
from pathlib import Path
import sys, importlib, importlib.util
import zipfile, hashlib
BASE=Path(__file__).resolve().parent

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate_inputs():
    assert sys.version_info[:2]==(3,13) and __debug__
    for line in (BASE/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        h,name=line.split('  ',1)
        file=(BASE/name).resolve()
        assert file.is_relative_to(BASE) and digest(file)==h,name
    vendor=BASE/'vendor/dqi_source.zip'
    assert digest(vendor)=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
    return vendor

def prepare():
    archive=validate_inputs()
    target=BASE/'stack/conf_build'
    target.mkdir(exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for member in z.infolist():
            p=(target/member.filename).resolve()
            assert p.is_relative_to(target)
            assert p.suffix.lower() not in {'.kmb','.kmx','.dll','.pyd','.so','.exe','.npz'}
        z.extractall(target)
        for member in z.infolist():
            if not member.is_dir():
                assert (target/member.filename).read_bytes()==z.read(member)
    for name in ('jet','receipts','stack/local','tmp'):(BASE/name).mkdir(exist_ok=True)
    print('Offline input manifest and pinned compiler archive fully checked.',flush=True)

def configure(v):
    import accepted_runtime as ar
    before=ar.pinned_sources()
    release=ar.RELEASE
    assert release.resolve().is_relative_to((BASE/'stack/conf_build').resolve())
    spec=importlib.util.spec_from_file_location('offline_release_v3',release/'build_release.py')
    boot=importlib.util.module_from_spec(spec);spec.loader.exec_module(boot)
    boot.validate_normalization()
    # Use the same native module paths and AST-verified normalized variants
    # without relying on the historical Linux runtime as a generator input.
    sys.path.insert(0,str(boot.V3))
    import integration_paths
    assert Path(integration_paths.__file__).resolve()==boot.V3/'integration_paths.py'
    sys.path[:0]=[str(release/'normalized'),str(boot.V3)]
    for name in boot.MODULES:
        mod=importlib.import_module(name)
        assert Path(mod.__file__).resolve()==release/'normalized'/(name+'.py')
    import integrated_pipeline as p
    assert Path(p.__file__).resolve()==ar.AFTER/'integration_v3/integrated_pipeline.py'
    p.configure(p.Options(first_two_charts=True,nested_norm=True,finish_seam=True,infinity3_finish=True))
    assert ar.pinned_sources()==before
    v.P=p
    v.Paths.enable_new_sources()
    for attr,name in (
        ('Phase','quotient_phase84_mask_guard'),('Last','last_return_retained_norm'),
        ('NewCore','transpose14_core'),('NewWindow','transpose14_window'),
        ('NewOuter','transpose_handoff_outer'),('MaskedPark','masked_parked_scale_phase'),
        ('NewTranspose','window_transpose_handoff'),('Paired','paired_phase62'),
        ('JointPhase','quotient_phase62'),('NewScan','zero_mask_scan'),('Adaptive','adaptive_gauge64')):
        mod=importlib.import_module(name)
        assert Path(mod.__file__).resolve().is_relative_to(ar.WORK)
        setattr(v,attr,mod)
    assert p.Arithmetic is v.Phase.Arithmetic is v.Last.A
    assert p.DirectArithmetic is v.Last.Original
    assert v.Last.Original.A is v.Last.A and v.Last.Original.Prior is v.Last.Nested
    assert p.Arithmetic.inverse_closed.__module__==p.Arithmetic.__name__
    p.Arithmetic.inverse_closed=v.Phase.inverse_closed
    p.Direct.Arithmetic=p.Extractor.Arithmetic=v.Last
    v.BaseExtractor=p.Extractor
    import first3_retained_norm_adapter as first3
    import inverse_retained_norm_deferred as retained
    v.First3,p.Extractor,v.RetainedNorm=first3,first3,retained
    p.Core,p.Window,p.Outer=v.NewCore,v.NewWindow,v.NewOuter
    v.NewOuter.core=v.NewCore
    v.NewWindow.transpose_tensor=v.NewTranspose
    v.NewCore.paired_scale=v.NewOuter.paired_scale=v.Paired
    assert p.Seam is not None
    p.Seam.Outer=v.NewOuter
    p.Scan=v.NewScan
    v.NewScan.Finish=p.Finish
    v.assert_bindings()
    v.runtime_bindings()
    print('Offline bindings checked. No Linux inputs or external verification receipts used.',flush=True)
if __name__=='__main__':prepare()

