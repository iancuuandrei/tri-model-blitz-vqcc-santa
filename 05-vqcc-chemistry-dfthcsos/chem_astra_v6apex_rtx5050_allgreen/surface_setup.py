from pathlib import Path
src=Path('joint_moves.py').read_text()
src=src.replace('tot1=tot2=0.', 'tot1=tot2=0.\n    base1=np.vdot(E,E)\n    cut=.01954**2')
src=src.replace('        total=f+alpha*grad1','''        # A change in one-body error costs little if its new value still
        # clears the target. Above the target, pay for the excess in full.
        before=base1+tot1
        total=f+.0015*grad1+.23*(np.maximum(0.,before+grad1-cut)-max(0.,before-cut))''')
src=src.replace('alpha=max(.003,min(1.0,law*max(0.,np.sqrt(e1)-19.45)))','alpha=[.024,.007,.0008,.042,.08,.012,.002][it%7] if e1<19.56**2 else [.07,.12,.19,.05][it%4]')
src=src.replace('        if it%7==6:alpha*=.15','        if it>=count-2 and e1>=19.62**2:alpha=.09')
src=src.replace('            if exact>np.sqrt(e1)+.08 and d2>=-1.e-6:', '            if exact>max(19.72,np.sqrt(e1)+.03) and d2>=-1.e-6:')
src=src.replace('[(2.6,.01948,2.1e-6,5.e-6,270),(9.,.01961,1.6e-6,3.e-6,310)]','[(.4,.01974,1.4e-6,4.e-6,320),(3.,.01964,1.7e-6,3.e-6,310)]')
src=src.replace("    info=json.loads((prev/'report.json').read_text())","    info=json.loads((prev/'report.json').read_text())")
Path('surface.py').write_text(src)
