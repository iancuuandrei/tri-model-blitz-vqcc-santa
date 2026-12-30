# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss,peak_rss
limit_rss(1100)
from readback import load,sys,os
assert os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and "torch" not in sys.modules
print("Reference arrays",list(load()[0]),"peak RSS",peak_rss())
