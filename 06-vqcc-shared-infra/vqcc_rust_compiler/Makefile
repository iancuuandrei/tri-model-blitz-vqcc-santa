# SPDX-License-Identifier: Apache-2.0
KICKMIX_SRC ?= ../../third_party/Qualtran/kickmix/src
PYTHON ?= ../../.venv/bin/python
export TMPDIR := $(CURDIR)/build
export PYTHONDONTWRITEBYTECODE := 1
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
CXXFLAGS := -std=c++20 -O3 -march=native -fno-strict-aliasing -ffunction-sections -fdata-sections -MD -MP -I$(KICKMIX_SRC)
K := $(KICKMIX_SRC)/kickmix
KMLIB := circuit/circuit circuit/circuit_util circuit/op_type circuit/mutable_circuit mem/util mem/monotonic_arena id/qubit_id id/bit_id util/binary_file_tools util/fixed_precision_angle_128 util/fixed_width_int
KMOBJ := $(addprefix build/km/,$(addsuffix .o,$(KMLIB)))
OBJ := $(patsubst src/%.cc,build/%.o,$(wildcard src/*.cc))

all: build/vqcc-forge
build/vqcc-forge: $(OBJ) $(KMOBJ)
	$(CXX) -Wl,--gc-sections -pthread $^ -o $@
build/km/%.o: $(K)/%.cc
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/%.o: src/%.cc
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Wall -Wextra -pthread -c $< -o $@
deps: $(KMOBJ)
test: all
	$(PYTHON) -B -m unittest discover -s tests -v
.PHONY: all deps test
-include $(KMOBJ:.o=.d) $(OBJ:.o=.d)
