from followup import *
def remaining():
    plan=json.loads(Path('broad_plan.json').read_text())
    # Preserve the three interrupted partial files and rerun all unfinished IDs.
    waiting=[]
    for label,ids,*params in plan:
        while Path(label+'.interrupted.json').exists():
            rec=json.loads(Path(label+'.interrupted.json').read_text())
            ids=ids[len(rec['completed']):]
            label=rec['retry']
        raw=Path(label+'.raw')
        if Path(label+'.done').exists():
            assert raw.exists() and sha(raw)==Path(label+'.done').read_text().strip()
            merge([raw])
            continue
        if raw.exists():
            merged=merge([raw])
            finished=[l.split()[1] for l in Path(label+'.log').read_text().splitlines() if l.startswith('F ')]
            assert finished==ids[:len(finished)]
            ids=ids[len(finished):]
            if not ids:
                check(json.loads(Path(label+'.plan.json').read_text()))
                continue
            rec=dict(completed=finished,retry=label+'r',sha256=sha(raw))
            Path(label+'.interrupted.json').write_text(json.dumps(rec,indent=2)+'\n')
            label=rec['retry']
        waiting.append((label,ids,*params))
    pr=queue(waiting)
    pr=merge(collect.archive())
    polish.finish()
    print('Follow-up finished',flush=True)
if __name__=='__main__':remaining()
