import json
d = json.load(open("main_bool_nets.json"))
for k, v in d.items():
    kk = v["k"]
    used = {j - kk for nd in v["nodes"] for j in nd["la"] + nd["lb"] if j >= kk}
    print(f"{k:18s}: total={len(v['nodes']):2d} internal={len(used):2d} ins={v['in_names']}")
