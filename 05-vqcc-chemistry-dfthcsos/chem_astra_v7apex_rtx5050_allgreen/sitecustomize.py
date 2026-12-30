# Modified 2026 V7-APEX: 440 MiB working set under 500 MB.
# SPDX-License-Identifier: Apache-2.0
"""Bound Windows CPU worker commitments and enforce a small hard working set."""
import sys, os, ctypes as ct, atexit, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if Path(sys.argv[0]).name not in ('train.py','experiment.py','accelerate.py','serial.py'):
    try:
        K=ct.WinDLL("kernel32",use_last_error=True)
        ptr=ct.c_void_p
        K.CreateJobObjectW.restype=ptr
        h=ptr(K.CreateJobObjectW(None,None))
        assert h and ct.sizeof(ptr)==8
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (x64), PROCESS_MEMORY.
        info=ct.create_string_buffer(144)
        ct.c_uint32.from_buffer(info,16).value=0x100
        ct.c_size_t.from_buffer(info,112).value=1430000000
        if not K.SetInformationJobObject(h,9,info,144) or not K.AssignProcessToJobObject(h,ptr(-1)):
            raise ct.WinError(ct.get_last_error())
        from working_set import limit_rss,peak_rss
        limit_rss(440)
        def record():
            buf=ct.create_string_buffer(144)
            assert K.QueryInformationJobObject(h,9,buf,144,None)
            peak=ct.c_size_t.from_buffer(buf,128).value
            with (ROOT/'helpers.jsonl').open('a') as out:
                print(json.dumps(dict(pid=os.getpid(),argv=sys.argv,peak_commit=peak,peak_rss=peak_rss(),torch='torch' in sys.modules)),file=out)
        atexit.register(record)
    except BaseException as e:
        print(repr(e),file=sys.stderr,flush=True)
        os._exit(85)


