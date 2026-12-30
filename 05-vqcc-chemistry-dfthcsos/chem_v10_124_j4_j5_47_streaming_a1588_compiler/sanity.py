# SPDX-License-Identifier: Apache-2.0
"""Additional interface and proof tests. These do not supply prices to the atlas."""

from compile47 import *
from verify47 import prove, decode


def run():
    tested = []
    for j in (4, 5):
        a = 1588
        rng = np.random.default_rng(124 + j)
        arbitrary = rng.integers(0, 128, (a, j), dtype="u1")
        flat = np.zeros_like(arbitrary)
        high = np.repeat(arbitrary[::16], 16, axis=0)[:a]
        cases = {
            "all_seven_bits": arbitrary,
            "zero": flat,
            "pure_high": high,
            "last_row_only": flat.copy(),
            "sign_extended": arbitrary.copy() & 63,
        }
        cases["last_row_only"][-1, 0] = 17
        cases["sign_extended"] |= (cases["sign_extended"] & 32) << 1
        for name, x in cases.items():
            for mode in ("strict", "sign"):
                if mode == "sign" and not signok(x):
                    try:
                        best(x, mode)
                    except AssertionError:
                        continue
                    raise AssertionError("sign invariant not enforced")
                e, _ = best(x, mode)
                circ = km.Circuit.from_file(io.BytesIO(serialize(e.ops, j)), "kmb")
                prove(decode(circ), circ.num_qubits, x, mode)
                tested.append([j, name, mode])
        w = synth_family(j)
        assert np.array_equal(w, read_words(ROOT / f"families/J{j}/words.npy"))
        try:
            directory("../outside")
        except ValueError:
            pass
        else:
            raise AssertionError("path check")
    save(
        ROOT / "sanity.json",
        dict(symbolic_only=tested, peak=peak(), synthetic_words_regenerated=True),
    )
    print(len(tested), "edge cases passed", peak())


if __name__ == "__main__":
    run()
