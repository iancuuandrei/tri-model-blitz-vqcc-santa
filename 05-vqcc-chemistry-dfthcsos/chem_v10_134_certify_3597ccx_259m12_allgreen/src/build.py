# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97) adaptation of Astra 89. Build a release in an empty directory using only source and the pinned table."""
import argparse,sys,subprocess,tempfile,json,time
from pathlib import Path
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from runtime100 import restrict,compile_native,peak

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",default=SRC/"inputs/lower.npz",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--log",required=True,type=Path)
    args=parser.parse_args()
    args.input=args.input.resolve(strict=True)
    args.out=args.out.resolve()
    args.log=args.log.resolve()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.log.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists() and any(args.out.iterdir()):parser.error("--out must be empty")
    temp=args.out.parent
    restrict(temp)
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir=temp,prefix="native100-") as t:
        restrict(t)
        version=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip()
        stages=compile_native(SRC,t)
        subprocess.run([sys.executable,"-I","-B","-u",SRC/"emit.py",args.input,args.out,args.log],check=True,cwd=t)
    receipt=json.loads(args.log.read_text("utf8"))
    receipt.update(compiler=version,native_stages=stages,driver=peak(),elapsed_s=round(time.monotonic()-start,3))
    args.log.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n","utf8",newline="\n")

if __name__=="__main__":main()
