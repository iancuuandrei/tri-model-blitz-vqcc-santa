# SPDX-License-Identifier: Apache-2.0
import numpy as np
from model import get_reference, load_sample
from refine import angular_descent

t, h0, g0 = get_reference()
u, w, h, tree = load_sample()
initial = np.load("runs/angle10.npz")["words"]
words, log = angular_descent(t, u, w, tree, 10, 75, "runs/long10.npz", initial, 832)
print(log[-1])
