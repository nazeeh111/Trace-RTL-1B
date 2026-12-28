CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -fPIC -Wall -Wextra
PYTHON ?= python3

all: _expand.so
	$(MAKE) -C ../transducer all

_expand.so: expand.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

check: all
	$(PYTHON) check_cubes.py

.PHONY: all check
