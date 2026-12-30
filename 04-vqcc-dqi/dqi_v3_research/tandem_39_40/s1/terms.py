# SPDX-License-Identifier: Apache-2.0
from isolated import s1,du,tw
from collections import Counter
for k,t in [(12,s1.tensor()),(6,du.multiplication_tensor())]:
    print(k,Counter((bool(a&((1<<k)-1)),bool(b&((1<<k)-1)),bool(c&((1<<k)-1)),bool(c>>k)) for a,b,c in t))
