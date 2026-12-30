# SPDX-License-Identifier: Apache-2.0
"""Merge only declared full-text reports with precise locators, by canonical identifier."""
import json,re,os
from pathlib import Path
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
root=Path(__file__).resolve().parents[1]
neon=['neon_moments','neon_phase','neon_reversible','neon_geometry']
ids={}
misc=[]
sizes={}
titles=set()
for folder in neon+['astra','fable','chair']:
    rows=json.loads((root/folder/'SOURCES.json').read_text(encoding="utf-8-sig"))
    tagged=set()
    for r in rows:
        url=r['url']
        if not (url.startswith("https://") and r.get('depth')=='full_text' and r.get('locator') and r.get('insight')):
            misc.append([folder,url])
            continue
        ar=re.search(r'arxiv\.org/(?:abs|pdf|src|html)/((?:[a-zA-Z.-]+/\d{7})|(?:\d{4}\.\d{4,5}))',url)
        key='arXiv:'+ar[1] if ar else url.split('#')[0]
        if key not in ids:
            title=r['title'].strip()
            simple=re.sub('[^0-9a-z]','',title.lower())
            assert simple not in titles
            titles.add(simple)
            ids[key]=dict(title=title,url="https://arxiv.org/abs/"+ar[1] if ar else url,uses=[])
        tagged.add(key)
        ids[key]['uses'].append({"member":folder,"locator":r["locator"],"insight":r["insight"]})
    sizes[folder]=len(tagged)
n=sum(any(u["member"] in neon for u in row['uses']) for row in ids.values())
c={"VERIFIED":{"scope":"Declared body consultations with locators, not an independent full read of every paper. Counts exclude local files.",
    "member_counts":sizes,"neon_consultations":sum(sizes[m] for m in neon),"neon_distinct":n,
    "all_consultations":sum(sizes.values()),"all_distinct":len(ids),"excluded_local":len(misc)}}
print(json.dumps(c,indent=2))
c['references']=dict(sorted(ids.items()))
c['excluded']=misc
(root/'SOURCES.json').write_text(json.dumps(c,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
md=["# Literatura consiliului DQI", "", "VERIFIED pentru inventar. Am unit versiunile PDF, HTML, rezumat și sursă cu același identificator. O intrare arată secțiunea consultată, conform raportului autorului. Nu implică parcurgerea fiecărui articol de la început la sfârșit. Sursele locale nu intră în total.", "",
    f"**{n} lucrări distincte la cei patru agenți Neon. {len(ids)} în total.** Detaliile și fișierele locale excluse sunt în [SOURCES.json](SOURCES.json).", ""]
for key,v in sorted(ids.items(),key=lambda z:z[1]['title'].lower()):
    md+=["### ["+v['title']+"]("+v['url']+")",""]
    for row in v['uses']:
        member=row['member']
        md+=["- ["+member.replace('_',' ')+"]("+member+"/SOURCES.json) · "+row['locator'].replace('\n',' ')]
    md+=[""]
(root/'LITERATURE.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
