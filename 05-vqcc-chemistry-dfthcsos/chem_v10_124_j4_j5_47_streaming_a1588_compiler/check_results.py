# SPDX-License-Identifier: Apache-2.0
"""Independent final checks on the delivered accounting and relative links."""

from guard import ROOT, peak
import json, re, hashlib
from decimal import Decimal


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


z = json.loads((ROOT / "results.json").read_text(encoding="utf8"))
text = (ROOT / "REPORT.md").read_text(encoding="utf8")
for ref in re.findall(r"\]\(([^)]+)\)", text):
    assert (ROOT / ref).is_file(), ref
for path, h in z["local_sha256"].items():
    assert digest(ROOT / path) == h, path
for path, rec in z["receipts"].items():
    assert digest(ROOT / path / "audit.json") == rec["receipt_sha256"]
    for row in rec["records"]:
        assert digest(ROOT / row["path"]) == row["sha256"]
assert len(z["matrix"]) == 123
assert len(list(ROOT.rglob("*.kmb"))) == z["stats"]["circuits"]
assert len(z["sanity"]["symbolic_only"]) == 16
assert (
    z["stats"]["peak_by_group"]["cases"]
    + max(z["stats"]["peak_by_group"][g] for g in ("refined", "families", "controls"))
    < 300000000
)
nchecks = 0
for ratio, plans in z["blueprints"].items():
    for s, p in [
        (s, p)
        for s in z["resources"]
        for p in plans
        if s["shape"] == p["shape"] and s["J"] == p["J"]
    ]:
        f = Decimal(ratio) * s["Q"]
        for target in (200, 210, 220):
            limit = p["limits"][str(target)]
            cap = target * 1000000
            c = limit["strict_integer_pass"]
            assert f * (s["T_nl"] + 2 * c) < cap <= f * (s["T_nl"] + 2 * c + 2)
            costs = [
                v[p["mode"]]["cost"] for v in z["matrix"] if v["A"] == s["A"] and v["J"] == s["J"]
            ]
            optimum = next(
                (k for k in range(s["N"]) if p["leader"] * (s["N"] - k) + min(costs) * k <= c), None
            )
            result = p["min_followers"][str(target)]
            assert (result["followers"] if result else None) == optimum
            if result:
                exact = f * (s["T_nl"] + 2 * int(result["pass_cost"]))
                # Match the correctly rounded JSON binary64 score. The budget
                # inequalities above always use unrounded decimal arithmetic.
                assert float(exact) == result["projected_score"]
                if ratio == "46.95":
                    assert exact == Decimal(str(result["projected_score"]))
            nchecks += 1
for row in z["full_synthetic_families"]:
    assert Decimal("46.95") * row["Q"] * (row["T_nl"] + 2 * int(row["pass_cost"])) == Decimal(
        str(row["projected"])
    )
print(
    "PASS",
    nchecks,
    "budget and minimum-count checks, source hashes, KMBs, receipts, Markdown links, six full-family projections",
    peak(),
)
