from pathlib import Path
src=next(Path.cwd().parent.parent.glob('chem_astra_gpu96_2x*'))
p=Path('lambda96.py')
s=(src/p.name).read_text().replace('folder.mkdir()','folder.mkdir(exist_ok=True)')
s=s.replace("if __name__=='__main__':tune",'''    # Promote only after a same-grid check and a fresh official evaluation.
    chosen=HERE/best['path']
    if chosen!=p:
        with np.load(chosen) as a:
            assert all(np.array_equal(z[k],a[k]) for k in ('angle_words','tree_edges'))
        shutil.copyfile(p,folder/'before.npz')
        shutil.copyfile(chosen,p)
        verified=table(p,raw)
        assert verified['passes'] and verified['sha256']==best['sha256']
        savejson(p.with_suffix('.cpu.json'),verified)
if __name__=='__main__':tune''')
p.write_text('# Colab V8 numerical promotion\n'+s,newline='\n')
p=Path('colab_run_v8.py')
s=p.read_text().replace('        for k in range(15):',"""        self.stage('lambda96.py',folder/'result.npz',force=True)
        for k in range(15):""")
p.write_text(s,newline='\n')
p=Path('smoke_v8.py')
s=p.read_text().replace('evaluate95,one96,unit96','evaluate95,one96,lambda96,unit96')
p.write_text(s,newline='\n')
p=Path('build_linux_so.sh')
s=p.read_text().replace(' '+chr(36)+'{V8_CXX_FLAGS:-}','')
p.write_text(s,newline='\n')
p=Path('leader.cpp')
p.write_text(p.read_text().replace('#if defined(__AVX512F__) && !defined(V8_LOW_MEMORY_BUILD)','#ifdef __AVX512F__'),newline='\n')

