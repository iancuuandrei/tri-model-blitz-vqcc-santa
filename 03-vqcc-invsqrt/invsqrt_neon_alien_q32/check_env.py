import os, sys, platform
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix")
import kickmix as km
import numpy as np
import scipy
print("Python:", sys.version)
print("kickmix:", km.__file__)
print("numpy:", np.__version__, "scipy:", scipy.__version__)
print("CircuitBuilder methods:", [m for m in dir(km.CircuitBuilder) if not m.startswith("_")])
