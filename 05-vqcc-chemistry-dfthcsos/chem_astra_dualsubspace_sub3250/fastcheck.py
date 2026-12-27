from pathlib import Path
src=Path('verify_all.py').read_text()
src=src.replace('def verify(circuit,required,edits=()):','def verify(circuit,required,edits=(),prefix=None,save=None):')
src=src.replace('    values=str(circuit).splitlines()', '''    # For appended mutations the entire original prefix is identical.
    # Fork a checked snapshot, including the independent sign dictionary.
    # A dropped phase is in the middle and always gets a full replay.
    if prefix is not None:
        assert all(i==-1 for i,_ in edits)
        q,z,phases,ccx=prefix
        q=q.copy();z=z.copy();phases=phases.copy();values=[]
    else:values=str(circuit).splitlines()''')
src=src.replace('    return ccx,len(phases)','    if save is not None:save.extend([q.copy(),z.copy(),phases.copy(),ccx])\n    return ccx,len(phases)')
src=src.replace('        ccx,n=verify(c,required);','        prefix=[]\n        ccx,n=verify(c,required,save=prefix);')
src=src.replace('try:verify(c,required,[(-1,s)])','try:verify(c,required,[(-1,s)],prefix=prefix)')
Path('checkmutations.py').write_text(src)