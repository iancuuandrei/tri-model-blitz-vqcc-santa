from batch import *
if __name__=='__main__':
    subprocess.run(WSL+['bash build_segments.sh'],check=True)
    pr=programs(Path('checkpoints')/sys.argv[1]/'best.csv')
    ids=top[:22]
    j=make_wave('windowpilot',ids,pr,3.8,848983,.47,'hot',.11,exe='segments')
    rc=spawn(j).wait()
    if rc!=0:raise RuntimeError(rc)
    check(j)
    print('pilot output ready',len(ids),flush=True)
