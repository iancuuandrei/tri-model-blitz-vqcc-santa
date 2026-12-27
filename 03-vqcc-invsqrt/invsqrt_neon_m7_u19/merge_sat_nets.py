"""merge_sat_nets.py — Merge verified CaDiCaL SAT-minimal nets into main_bool_nets.json and print size drop!"""
import json, os

base = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base, "main_bool_nets_v2.json")) as fp:
    m = json.load(fp)
with open(os.path.join(base, "_sat_mc_main_nets.json")) as fp:
    s1 = json.load(fp)
with open(os.path.join(base, "_sat_mc_hard_nets.json")) as fp:
    s2 = json.load(fp)

mapping = {
    "y3_pre16": s1.get("y3_pre16"),
    "y3_xor_y4_pre15": s1.get("y34_pre15"),
    "y4_xor_y5_pre14": s1.get("y45_pre14"),
    "y5_post14": s1.get("y5_p14_v62_f23"),
    "y4_end_first": s1.get("y4_end_v62_y6"),
    "v5_xor_y5": s1.get("v5_xor_y5_6in"),
    "ret_v4": s2.get("ret_v4_y37_v3") or s1.get("ret_v4_y37_v3"),
    "ret_v3": s2.get("ret_v3_y38_v2"),
    "y6_from_v7_y78": s2.get("y6_from_v61_y7"),
}

for k, new_net in mapping.items():
    if new_net is None:
        continue
    old_n = len(m[k]["nodes"]) if k in m else 999
    new_n = len(new_net["nodes"])
    m[k] = new_net
    print(f"  UPGRADED {k:20s}: {old_n:2d} -> {new_n:2d} ANDs (in={new_net['in_names']})")

with open(os.path.join(base, "main_bool_nets.json"), "w") as fp:
    json.dump(m, fp, indent=2)
print("Updated main_bool_nets.json!")
