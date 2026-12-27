# SPDX-License-Identifier: Apache-2.0
"""Promote a strictly better verified candidate and archive the previous certified files."""

import json
import shutil
from audit import HERE, RUN, validate, main as write_manifest


def promote():
    logs = HERE / "runs"
    candidate = logs / "four_eval" / RUN.name
    new_report = candidate.parent / "verified.json"
    previous_report = logs / "verified.json"
    previous_stats = logs / f"{RUN.name}-circuits.json"
    backup = logs / "six_eval"
    old = json.loads(previous_report.read_text())
    new = json.loads(new_report.read_text())
    validate(old, RUN)
    validate(new, candidate)
    if new["score"] >= old["score"]:
        raise ValueError("The four-lane candidate did not improve the official score.")
    if (candidate / "submission.npz").read_bytes() != (RUN / "submission.npz").read_bytes():
        raise ValueError("This comparison requires the exact same factorization.")
    stats = json.loads((logs / "four-circuits.json").read_text())
    assert len(stats) == new["num_circuits"]
    assert sum(x["toffoli"] for x in stats) * 2 == new["resources"]["angles_toffoli"]
    # Preserve the physical directory scored under the submission_astra_femoco name.
    for directory in (RUN, candidate, backup):
        if not directory.resolve().is_relative_to(HERE.resolve()):
            raise ValueError("Unexpected deployment path")
    backup.mkdir(exist_ok=False)
    shutil.copyfile(previous_report, backup / "verified.json")
    shutil.copyfile(previous_stats, backup / "circuits.json")
    shutil.copyfile(HERE / "results_astra_real_femoco.json", backup / "results.json")
    RUN.rename(backup / RUN.name)
    try:
        candidate.rename(RUN)
        shutil.copyfile(new_report, previous_report)
        shutil.copyfile(logs / "four-circuits.json", previous_stats)
        write_manifest()
    except Exception:
        if RUN.exists():
            RUN.rename(candidate)
        (backup / RUN.name).rename(RUN)
        shutil.copyfile(backup / "verified.json", previous_report)
        shutil.copyfile(backup / "circuits.json", previous_stats)
        shutil.copyfile(backup / "results.json", HERE / "results_astra_real_femoco.json")
        raise


if __name__ == "__main__":
    promote()
