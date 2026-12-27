# SPDX-License-Identifier: Apache-2.0
"""Compact working sets near the central polynomial exchange."""
from contextlib import contextmanager
from residual import Residual
from decoder import Decoder


class Tight(Residual,Decoder):
    @contextmanager
    def flag(self,a):
        # Keep the AND ladder while enough of the high row is vacant.
        test = self.zero if len(self.live)<1280 else super().flag
        with test(a) as z:
            yield z

    @contextmanager
    def pivot_inverse(self,a,m):
        # Release the two norm levels of the outer inverse when just
        # a few coefficients remain and the pivot log is at its longest.
        if m>=8:
            with self.reciprocal(a) as w:
                yield w
        else:
            c = self.alloc()
            with self.reciprocal(a) as w:
                self.linear(w,c)
            yield c
            mask = self.measure(c)
            with self.reciprocal(a) as w:
                self.z(w,mask)

