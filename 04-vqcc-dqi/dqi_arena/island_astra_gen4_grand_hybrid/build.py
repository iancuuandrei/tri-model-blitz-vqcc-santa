# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Synthesize and validate the submission. No previously generated binaries are read."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import kickmix as km
from dqi.verify_submission_dqi import ProblemSpecDQI, validate_registers
from decoder import Decoder as FixedDecoder
from projective import RandomizedDecoder
from cubic import CubicDecoder

Decoder = RandomizedDecoder
VARIANTS = {"rotating": RandomizedDecoder, "fixed": FixedDecoder, "cubic": CubicDecoder}
STEMS = {"rotating": "dqi_gen4_grand_hybrid", "fixed": "dqi_gen4_fixed", "cubic": "dqi_gen4_cubic"}


def compile_circuit(engine=None):
    stream = io.StringIO()
    d = (engine or Decoder)(12, 35, stream.write)
    d.run()
    c = km.Circuit(stream.getvalue())
    stream.close()
    validate_registers(c, ProblemSpecDQI.benchmark_instance())
    stats = c.operation_statistics()
    assert stats.num_toffoli_like == sum(d.cost.values()) and c.num_qubits == d.peak
    assert stats.num_t_like == stats.num_z_pow() == 0
    buf = io.BytesIO()
    c.to_file(buf, format="kmb")
    data = buf.getbuffer()
    info = dict(
        degree=12,
        t=35,
        num_qubits=c.num_qubits,
        max_toffoli_count=stats.num_toffoli_like,
        num_ops=len(c),
        num_bits=c.num_bits,
        by_stage=d.cost,
        peak_by_stage=d.peak_log,
        bytes_kmb=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    return data, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, help="Compiler schedule (default rotating).")
    parser.add_argument("--out", help="Output stem, or - for binary stdout.")
    parser.add_argument(
        "--check", metavar="KMB", type=Path, help="Rebuild in memory and compare without writing."
    )
    parser.add_argument("--report", type=Path, help="Save a separate JSON build record.")
    args = parser.parse_args()
    start = time.monotonic()
    if not args.out:
        args.out = STEMS[args.variant or "rotating"]
    binary, info = compile_circuit(VARIANTS.get(args.variant))
    print(json.dumps(info, indent=2), file=sys.stderr, flush=True)
    if args.check is not None:
        with args.check.open("rb") as previous:
            digest = hashlib.sha256()
            for i in range(0, len(binary), 1 << 20):
                block = previous.read(1 << 20)
                if block != binary[i : i + (1 << 20)]:
                    raise SystemExit("Byte comparison failed.")
                digest.update(block)
            if info["sha256"] != digest.hexdigest():
                raise SystemExit("Rebuilt circuit differs from the checked binary.")
            if previous.read(1):
                raise SystemExit("Unexpected trailing data.")
        print("Rebuild matched the on-disk binary.", file=sys.stderr, flush=True)
    elif args.out == "-":
        sys.stdout.buffer.write(binary)
    else:
        stem = Path(args.out)
        stem.with_suffix(".kmb").write_bytes(binary)
        stem.with_suffix(".build.json").write_text(json.dumps(info, indent=2) + "\n")
    if args.report is not None:
        args.report.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Elapsed {time.monotonic() - start:.2f} seconds", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
