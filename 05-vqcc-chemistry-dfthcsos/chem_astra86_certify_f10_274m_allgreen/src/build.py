# SPDX-License-Identifier: Apache-2.0
"""Build a release in an empty directory using only source and the pinned table."""
import argparse,sys,subprocess,tempfile,json,time
from pathlib import Path
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from runtime86 import restrict,compile_native,peak

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--log",required=True,type=Path)
    parser.add_argument("--polish",action="store_true",help="Reproduce optional bounded probe as a separate log")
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
    with tempfile.TemporaryDirectory(dir=temp,prefix="native86-") as t:
        restrict(t)
        version=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip()
        stages=compile_native(SRC,t)
        if args.polish:
            subprocess.run([sys.executable,"-I","-B","-u",SRC/"polish.py",args.input,args.log.with_suffix(".probe.json")],check=True,cwd=t)
        subprocess.run([sys.executable,"-I","-B","-u",SRC/"emit.py",args.input,args.out,args.log],check=True,cwd=t)
    receipt=json.loads(args.log.read_text("utf8"))
    receipt.update(compiler=version,native_stages=stages,driver=peak(),elapsed_s=round(time.monotonic()-start,3))
    args.log.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n","utf8",newline="\n")

if __name__=="__main__":main()
