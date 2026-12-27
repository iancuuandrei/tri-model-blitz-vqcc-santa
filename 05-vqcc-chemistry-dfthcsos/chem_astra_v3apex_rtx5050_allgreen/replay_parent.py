# SPDX-License-Identifier: Apache-2.0
"""Optional cold replay of the V2 parent from raw FCIDUMP. No stored angles or weights are loaded."""
from pathlib import Path
import sys, os, json, hashlib, ctypes, types
BASE=Path(__file__).resolve().parent
os.environ["DFTHCSOS"]=str(BASE.parents[1]/"data"/"official"/"verifiers"/"dfthcsos")
sys.dont_write_bytecode=True

def sha(path):
    with open(path,"rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()

def main(name):
    folder=BASE/"provenance"/name
    history=[json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
    sources=history[0]["sources"]
    for f,h in sources.items():
        assert sha(folder/f)==h
    sys.path.insert(0,str(folder))
    import apex as a
    import train_v2apex as trainer
    assert Path(trainer.__file__).parent==folder and Path(a.__file__).parent==folder
    # The V2 entrypoint invokes tournament() after saving continuous.npz.
    # Return at precisely that handoff, before building any integer grids.
    shim=types.ModuleType("quantize")
    shim.tournament=lambda *args:dict(status="continuous_only")
    sys.modules["quantize"]=shim
    trainer.HERE=BASE
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.restype=ctypes.c_void_p
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
    handle=kernel.CreateMutexW(None,False,"Local\\FeMoCoV3ApexDevice0")
    assert handle and ctypes.get_last_error()!=183
    assert int(a.subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))>=4608
    t=a.t
    t.set_num_threads(2)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(2688*a.MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    log=a.Log(BASE/"replays"/name)
    try:
        native=a.Native()
        raw=a.Raw()
        raw.dual()
        assert raw.hashes==history[1]["hashes"]
        result=trainer.cold(raw,native,name,log)
        expected=next(v["e_c_mHa"] for v in history if v["tag"]=="continuous")
        pins=(BASE/"provenance"/"V2_SHA256SUMS.txt").read_text().splitlines()
        ref=next(v.split()[0] for v in pins if v.endswith(f"  runs/{name}/continuous.npz"))
        got=sha(log.path/"continuous.npz")
        log("replayed",stage=True,expected_sha256=ref,actual_sha256=got,identical=(got==ref),
            e_c_mHa=result["continuous"]["e_c_mHa"],historical_e_c_mHa=expected)
    finally:
        trainer.flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/a.MIB)

if __name__=="__main__":
    assert sys.argv[1:] in (["R11"],["R10"])
    main(sys.argv[1])
