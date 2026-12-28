CXX ?= c++
CXXFLAGS ?= -O3 -fPIC -Wall -Wextra -std=c++17
PYTHON ?= python3

all: _descent.so _antichain.so

_antichain.so: antichain.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

_descent.so: spin_descent.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

.PHONY: all
