"""Compile the 9-bit interpolation experiment, and score it using the original CLI."""
from pathlib import Path
import contextlib,os,runpy,sys
from synth import build

def main():
    directory='submission_9bit'
    build('lift9_0.npz',directory)
    print('running 9-bit CLI',flush=True)
    path=str(Path(os.environ["V"])/'verify.py')
    args=sys.argv[:]
    try:
        sys.argv=[path,directory]
        with open('verified_9bit.json','w') as stream,contextlib.redirect_stdout(stream):
            runpy.run_path(path,run_name='__main__')
    finally:
        sys.argv=args

if __name__=='__main__':main()
