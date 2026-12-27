# SPDX-License-Identifier: Apache-2.0
"""Optional cubic continuation for a pair of adjacent discrepancy zeros."""
from contextlib import ExitStack
from field import sq
from tight import Tight


class TwoDrops(Tight):
    max_drops = 2

    def stop_key(self,u):
        return sum(u[-3:],())

    def extra_step(self,u,v,h,t,s,w,f):
        # The ordinary filter has zero coefficients on this branch. It
        # can run unchanged. Add only the cubic continuation to its target.
        j = len(v)
        stage = self.stage
        self.stage = 'cubic'
        with ExitStack() as stack:
            use = stack.enter_context
            active = use(self.zero(u[-1]+u[-2]))
            tail = u[-3::-1]
            fourth = use(self.dot(list(zip(u[:-2],h[j+3:2*j+2],strict=True))))
            r = use(self.dot([(t,fourth,sq()),(s,f,sq())]))
            if j==2:
                # The initial polynomial on this branch is the constant 1.
                self.gate(active,w,v[1])
                self.gate(active,r,v[0])
            else:
                ia = use(self.reciprocal(tail[0]))
                quotient = []
                for i,x in enumerate((t,s,w,r)):
                    terms = list(zip(quotient[::-1],tail[1:i+1]))
                    y = use(self.dot(terms,[x])) if terms else x
                    coeff = use(self.dot([(y,ia)]))
                    quotient.append(use(self.select(coeff,active)))
                self.convolve(u[:-2],quotient[::-1],v)
        self.stage = stage

