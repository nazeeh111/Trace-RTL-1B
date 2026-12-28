CXX ?= c++
CXXFLAGS ?= -O3 -fPIC -Wall -Wextra -std=c++17
PYTHON ?= python3

all: _capability.so

_capability.so: capability.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

.PHONY: all
