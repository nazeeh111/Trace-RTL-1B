CXX ?= c++
FLAGS = -std=c++17 -O3 -Wall -Wextra -fno-strict-aliasing -ffp-contract=off -fPIC -shared
PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: all check
all: _precedence.so

_precedence.so: ordered.cpp ../expert/lifetime.cpp ../expert/phase.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

check: all
	$(PYTHON) precedence.py
