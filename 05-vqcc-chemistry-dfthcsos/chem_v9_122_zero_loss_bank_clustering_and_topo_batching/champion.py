# SPDX-License-Identifier: Apache-2.0
"""Local #100 sparse 6+6 compiler entry, with a reversible affine selection change."""

from shear import *
import types, ast, shutil
import compile122 as cc


def staged():
    # The sparse priority path is pure Python. Skip registration of the two unused
    # native dense-search libraries, retaining every Python function verbatim.
    src = AST / "src"
    sys.path.insert(0, str(src))
    for name, prefix in [("leader", "lib"), ("follower93", "ranklib")]:
        path = src / (name + ".py")
        code = ast.parse(path.read_text(encoding="utf8"))
        code.body = [
            node
            for node in code.body
            if not (
                isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]).split(".")[0] == prefix
            )
        ]
        mod = types.ModuleType(name)
        mod.__file__ = str(path)
        sys.modules[name] = mod
        setattr(mod, prefix, None)
        exec(compile(code, str(path), "exec"), mod.__dict__)
    import follow100

    return follow100


def shear10():
    q = np.load(FILES["champ"])["angle_words"]
    f = staged()
    for rec in attempt(q):
        ops = []
        for j, a in zip((0, 3), rec["axes_shift"]):
            ops.extend(("CX", 4 + h, j) for h in range(7) if a >> h & 1)
            if (a & 92).bit_count() % 2:
                ops.append(("X", j))
        ix = np.arange(len(q))
        for g in ops:
            ix ^= (1 if g[0] == "X" else ((ix >> g[1]) & 1)) << g[-1]
        assert np.array_equal(ix[ix], np.arange(len(q)))
        try:
            trace, m = f.compile100(q[ix], rec)
        except (ValueError, AssertionError) as err:
            print("rejected", rec, repr(err))
            continue
        raw = cc.hc.codec.encode_kmb(ops + trace + ops[::-1])
        x, y = cc.ends(q, 10)
        r = cc.verify(raw, x, y, 12210, strict=False)
        assert r["ccx"] == 177
        report = rec | m | r | dict(engine="priority_66_high_control", bracket=ops)
        cc.save(D / "B10.kmb", raw, report)
        print(report, peak(), flush=True)
        return
    raise RuntimeError("No valid plan")


if __name__ == "__main__":
    shear10()
