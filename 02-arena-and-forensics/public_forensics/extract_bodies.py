import glob, html, json, re

def clean(s):
    if not s:
        return ""
    s = re.sub(r"<br\s*/?>", "\n", s)
    s = re.sub(r"</p>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\n{3,}", "\n\n", html.unescape(s)).strip()

wanted = {"768065", "753451", "751951", "756476", "771192", "771910", "753092", "755427", "755302", "752010", "768323", "755495"}
out = []
for p in sorted(glob.glob(r"D:\tri-model-blitz\00-alphaevolve-arena\public_forensics\forum_rulings*.txt")):
    txt = open(p, encoding="utf-8", errors="replace").read()
    for part in txt.split("================ TOPIC ")[1:]:
        if " ================\n" not in part:
            continue
        tid, rest = part.split(" ================\n", 1)
        if tid not in wanted:
            continue
        try:
            d = json.loads(rest.strip())
            out.append(f"## TOPIC {tid}")
            for k, v in d.items():
                if k != "comments" and v not in (None, "", []):
                    out.append(f"- **{k}**: {clean(str(v))[:4000]}")
        except Exception as e:
            out.append(f"## TOPIC {tid} ERR: {e}")

outp = r"D:\tri-model-blitz\00-alphaevolve-arena\public_forensics\forum_topic_bodies.md"
open(outp, "w", encoding="utf-8").write("\n\n".join(out))
print("Wrote", outp, "chars:", sum(len(x) for x in out))
