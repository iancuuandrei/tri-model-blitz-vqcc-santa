#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert between .kmb and .kmx with the official kickmix module.  python kmb2kmx.py IN OUT"""
import sys
import kickmix as km
src, dst = sys.argv[1], sys.argv[2]
c = km.Circuit.from_file(src, format=src.rsplit('.', 1)[1])
c.to_file(dst, format=dst.rsplit('.', 1)[1])
print(dst, 'qubits', c.num_qubits, 'ops', len(c))
