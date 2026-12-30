# SPDX-License-Identifier: Apache-2.0
"""A fixed-order control using the same ten checks, positions and alphabet."""

from multiedit import *


def control():
    p = json.loads((family("margin_multi10") / "plan.json").read_text())
    plan = json.loads((family("margin_cluster") / "plan.json").read_text())
    with np.load(FILES["margin"]) as src:
        z = dict(src)
    perm = plan["edge_new_to_old"]
    z["angle_words"] = z["angle_words"][:, perm]
    z["tree_edges"] = z["tree_edges"][perm]
    q = z["angle_words"]
    amp = signals(z)
    I = np.arange(len(q))
    checks = np.array(p["checks"], dtype="uint32")
    target = np.load(family("margin_multi10") / "submission.npz")["angle_words"]
    v = bits(target[:, 65:70] ^ target[:, 70:])[:, :, :6].reshape(len(q), 30)
    word = v.astype("uint32") @ (1 << np.arange(30, dtype="uint32"))
    desired = parity(word[:, None], checks[None, :]).astype(int) @ (
        1 << np.arange(len(checks))
    )
    score = 0.0
    y = q.copy()
    # Restrict the assignment to one possible row at every address.
    for s in range(0, len(q), 56):
        t = slice(s, s + 56)
        bins = [np.array([j]) for j in range(len(q[t]))]
        res = solver(q[t], amp[:, t], checks, desired[t], bins)
        if res is None:
            raise ValueError("infeasible fixed-order assignment")
        assert np.array_equal(res[1], np.arange(len(q[t])))
        y[t] = res[2]
        score += res[0]
    assert np.array_equal(
        (y[:, 65:70] ^ y[:, 70:]) >> 6, ((y[:, 65:70] ^ y[:, 70:]) >> 5) & 1
    )
    write(
        "margin_control",
        z,
        (score, I, y),
        dict(
            source="margin",
            edges=perm,
            checks=checks,
            trial=p["trial"],
            row_permutation=False,
        ),
    )
    from polish import refine

    refine("margin_control")


if __name__ == "__main__":
    control()
