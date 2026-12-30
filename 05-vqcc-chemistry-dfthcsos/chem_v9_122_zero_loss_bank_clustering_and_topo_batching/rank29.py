# SPDX-License-Identifier: Apache-2.0
"""A local #112 compiler experiment. Enable its native plane search at m=29.
Only this module changes the loaded compiler. The verifier is never modified.
"""

from compile122 import *
import inspect, engines


def enable():
    fn = inspect.getsource(engines.planes)
    assert fn.count("L != 7 or m >= 30") == 1
    exec(fn.replace("L != 7 or m >= 30", "L != 7 or m >= 29"), engines.__dict__)


def test(n):
    src = family(n + "_cluster")
    p = family(n + "_planes")
    for key in [
        "submission.npz",
        "tree_edges.npy",
        "metrics.json",
        "plan.json",
        "chemistry.json",
    ]:
        shutil.copyfile(src / key, p / key)
    for k in range(14):
        for ext in ("json", "kmb"):
            file = f"angle_k_{k}.{ext}"
            shutil.copyfile(src / file, p / file)
    a = np.load(p / "submission.npz")["angle_words"]
    x, y = ends(a, 14)
    dst = p / "angle_k_14.kmb"
    old = json.loads((src / dst.with_suffix(".json").name).read_text())
    raw, meta = hc.dynamic(x, y, 112, speed=2)
    assert meta["rank"] == 29
    r = verify(raw, x, y, 12214, strict=True)
    save(dst, raw, r | meta | dict(plane29=True, previous_ccx=old["ccx"]))
    print(n, old["ccx"], r["ccx"], meta, peak(), flush=True)
    if r["ccx"] < old["ccx"]:
        recover(n + "_planes")


if __name__ == "__main__":
    enable()
    for n in sys.argv[1:]:
        test(n)
