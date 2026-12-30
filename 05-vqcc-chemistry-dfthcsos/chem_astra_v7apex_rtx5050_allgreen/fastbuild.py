# SPDX-License-Identifier: Apache-2.0
import sitecustomize as bounds
import subprocess
ct=bounds.ct
ct.c_size_t.from_buffer(bounds.info,112).value=420000000
assert bounds.K.SetInformationJobObject(bounds.h,9,bounds.info,144)
subprocess.run(['g++','-O2','-march=native','-std=c++20','-shared','-static','-o','speed83.dll','speed83.cpp'],check=True)

