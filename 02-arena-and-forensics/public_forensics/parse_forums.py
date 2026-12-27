import glob, json, re, os

def clean_html(s):
    if not s: return ""
    s = re.sub(r'<br\s*/?>', '\n', s)
    s = re.sub(r'</p>', '\n', s)
    s = re.sub(r'<[^>]+>', '', s)
    s = s.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&').replace('&quot;', '"').replace('&#39;', "'")
    return re.sub(r'\n{3,}', '\n\n', s).strip()

for path in sorted(glob.glob(r'D:\tri-model-blitz\00-alphaevolve-arena\public_forensics\forum_rulings*.txt')):
    txt = open(path, encoding='utf-8', errors='replace').read()
    parts = txt.split('================ TOPIC ')
    out = []
    for p in parts[1:]:
        if ' ================\n' not in p:
            continue
        tid, rest = p.split(' ================\n', 1)
        rest = rest.strip()
        try:
            d = json.loads(rest)
            title = d.get('title') or d.get('name') or ''
            author = d.get('authorName') or d.get('author') or ''
            date = d.get('postDate') or ''
            out.append(f'## TOPIC {tid}: {title} (by {author}, {date})')
            body = clean_html(d.get('firstMessage') or d.get('body') or d.get('content') or '')
            if body:
                out.append(body[:3000])
            comments = d.get('comments') or d.get('messages') or []
            for c in comments:
                ca = c.get('authorName') or c.get('author') or ''
                cd = c.get('postDate') or ''
                cm = clean_html(c.get('message') or c.get('body') or c.get('content') or '')
                out.append(f'  - **{ca}** ({cd}): {cm[:2000]}')
        except Exception as e:
            out.append(f'## TOPIC {tid} (RAW fallback, err={e})')
            out.append(rest[:2500])
    outp = path.replace('.txt', '_CLEAN.md')
    open(outp, 'w', encoding='utf-8').write('\n\n'.join(out))
    print(os.path.basename(outp), '-> lines:', sum(x.count('\n')+1 for x in out))
