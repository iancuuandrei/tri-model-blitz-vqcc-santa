# SPDX-License-Identifier: Apache-2.0
# Adapted from Syed Asad Ali's v7_pipeline.py and normalized V3 import configuration.
"""Bind the source-built Windows implementation with a fresh manifest.

Historical Linux binaries and historical verification results are not inputs to
the native generator. Each included source is checked before compiler setup.
All the native gate choices below are fixed, including the two chart options.
"""
from pathlib import Path
from importlib import import_module
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def configure(v,stack):
    work=v.Paths.WORK
    assert sys.platform=='win32' and sys.version_info[:2]==(3,13) and __debug__
    assert work==stack/'conf_build/dqi_source/src/controller_work'
    assert v.P is None and v.Runtime is None
    import kickmix as km
    lib=Path(km.__file__).resolve()
    assert lib.suffix=='.pyd'
    native=json.loads((ROOT/'native_hashes.json').read_text())
    for name,want in native.items():
        assert sha(ROOT/'native_sources'/name)==want,name
        assert sha(lib.parent/name)==want,name
    vendor=json.loads((ROOT/'vendor_hashes.json').read_text())
    inputs={k.removeprefix('vendor/syed/'):h for k,h in vendor.items() if k.startswith('vendor/syed/')}
    for name,want in inputs.items():assert sha(stack/'conf_build'/name)==want,name
    # The historical component manifests are text provenance for the Linux build.
    # Record them separately from the runtime we are actually using.
    manifests={}
    for version in ('v4','v6','v7'):
        path=work/'after_v3'/('integration_'+version)/'NATIVE_COMPONENT_GATES.json'
        data=json.loads(path.read_text())
        assert data['components'] and all(x['passed_status'].startswith('PASS_') for x in data['components'])
        manifests[version]=dict(sha256=sha(path),components=len(data['components']))
    old=work/'after_c5/integration_v3'
    canonical=work/'after_c5/release_v3'
    sys.path.insert(0,str(old))
    paths=import_module('integration_paths')
    assert paths.HERE==old
    sys.path[:0]=[str(canonical/'normalized'),str(old)]
    for name in ('window_tensor_shared','local_flag_window','direct_carry_first2'):
        obj=import_module(name)
        assert Path(obj.__file__)==canonical/'normalized'/(name+'.py')
    p=v.P=import_module('integrated_pipeline')
    assert Path(p.__file__)==old/'integrated_pipeline.py'
    p.configure(p.Options(first_two_charts=True,nested_norm=True,finish_seam=True,infinity3_finish=True))
    v.Paths.enable_new_sources()
    for attr,name in (
        ('Phase','quotient_phase84_mask_guard'),('Last','last_return_retained_norm'),
        ('NewCore','transpose14_core'),('NewWindow','transpose14_window'),
        ('NewOuter','transpose_handoff_outer'),('MaskedPark','masked_parked_scale_phase'),
        ('NewTranspose','window_transpose_handoff'),('Paired','paired_phase62'),
        ('JointPhase','quotient_phase62'),('NewScan','zero_mask_scan'),('Adaptive','adaptive_gauge64')):
        mod=import_module(name)
        assert Path(mod.__file__).is_relative_to(work)
        setattr(v,attr,mod)
    assert p.Arithmetic is v.Phase.Arithmetic is v.Last.A
    assert p.DirectArithmetic is v.Last.Original
    p.Arithmetic.inverse_closed=v.Phase.inverse_closed
    p.Direct.Arithmetic=p.Extractor.Arithmetic=v.Last
    v.BaseExtractor=p.Extractor
    p.Extractor=v.First3=import_module('first3_retained_norm_adapter')
    v.RetainedNorm=import_module('inverse_retained_norm_deferred')
    p.Core=v.NewCore
    p.Window=v.NewWindow
    p.Outer=v.NewOuter
    v.NewOuter.core=v.NewCore
    v.NewWindow.transpose_tensor=v.NewTranspose
    v.NewCore.paired_scale=v.NewOuter.paired_scale=v.Paired
    p.Seam.Outer=v.NewOuter
    p.Scan=v.NewScan
    v.NewScan.Finish=p.Finish
    v.assert_bindings()
    record=dict(platform=sys.platform,linux_host_inputs=[],local_kickmix=sha(lib),
                native_files=len(native),syed_files=len(inputs),historical_manifests=manifests,
                native_hashes=sha(ROOT/'native_hashes.json'),vendor_hashes=sha(ROOT/'vendor_hashes.json'),
                bindings=v.runtime_bindings())
    (stack/'native_runtime.json').write_text(json.dumps(record,indent=2))
    print('Bound source-built Windows runtime',record['local_kickmix'],flush=True)
