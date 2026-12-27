from certify import *
if __name__=='__main__':
    assert __debug__
    state=json.loads(Path('lineage.json').read_text())
    assert sha(FINAL+'.csv')==state['sha256']
    mode=sys.argv[1]
    if mode=='prepare':
        label='pre_project'
        prog=merge(state['sequence']+['release'],label)
        # Keep this certified branch even if all extra candidates lose.
        ids=sorted((i for i in prog if len(prog[i])>=176 and len(prog[i])>target[i]),key=lambda i:(target[i]-len(prog[i]),i))
        writeblocks('project.cases',ids,prog,'c')
        Path('project_plan.json').write_text(json.dumps(dict(predecessors=state['sequence']+['release'],input_sha256=sha(label+'.csv'),ids=ids),indent=2)+'\n')
        print('eligible',len(ids))
    elif mode=='merge':
        seq=state['sequence']+[name for name in ['release','project'] if name not in state['sequence']]
        x=json.loads(Path('project_plan.json').read_text())
        assert [r.split()[0] for r in Path('project.log').read_text().splitlines()]==x['ids'][:220]
        assemble(seq,None)
    else:raise ValueError(mode)