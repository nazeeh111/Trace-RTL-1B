CXX ?= g++
CXXFLAGS ?= -std=c++17 -fPIC -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra

_approx.so: approx.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@

.PHONY: check
check: _approx.so
	python3 estimator.py
