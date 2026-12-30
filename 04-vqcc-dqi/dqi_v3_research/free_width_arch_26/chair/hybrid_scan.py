# SPDX-License-Identifier: Apache-2.0
"""Exact same input, mask and allocation as direct.py, with a different solver."""
from short_mask import hybrid,ROOT26
import importlib.util
def main():
    spec=importlib.util.spec_from_file_location('dqi26_run',ROOT26/'chair'/'direct.py')
    v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    v.run(hybrid,880,'hybrid_scan')
if __name__=='__main__':main()
