CXX ?= c++
FLAGS = -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -fPIC -shared
PYTHON ?= python3
.PHONY: all check

all: _symmetry.so
_symmetry.so: symmetry.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

check: all
	$(PYTHON) residual.py
all: _orbits.so
_orbits.so: orbits.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@
