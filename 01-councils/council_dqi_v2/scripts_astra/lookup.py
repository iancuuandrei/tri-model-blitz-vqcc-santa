"""Look up a call by id or enumerate a function's occurrences in execution order."""
from common import *
from audit_final import tsv
from argparse import ArgumentParser
def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('search',help='call ID or exact name, e.g. stream or _body')
    parser.add_argument('--stage');parser.add_argument('--limit',type=int,default=5)
    arg=parser.parse_args()
    ids={}
    for row in tsv('calls.tsv'):
        if arg.search not in (row['id'],row['function']):continue
        if arg.stage and row['stage']!=arg.stage:continue
        ids[int(row['id'])]=row
    if arg.search.isdigit() and int(arg.search)>=1000000:
        ids[int(arg.search)]={}
    if not ids:raise SystemExit('No matching source calls')
    targets=sorted(ids)[:arg.limit]
    raw={int(r['id']):r for r in tsv('masks.tsv.gz') if int(r['id']) in targets}
    post={int(r['id']):r for r in tsv('release/calls.tsv.gz') if int(r['id']) in targets}
    result=[]
    for i in targets:
        item=dict(source=ids[i],released=post.get(i,'subsumed by replacement or deletion'))
        if i in raw:
            item['source_lifetime']={k:raw[i][k] for k in ('idle_S_ranges','idle_entry_state_ranges',
                'idle_extra_live_ranges','valid_free_entire_ranges','peak_allocated','peak_interval')}
        result.append(item)
    print(json.dumps(dict(total=len(ids),displayed=result),indent=2))
if __name__=='__main__':main()
