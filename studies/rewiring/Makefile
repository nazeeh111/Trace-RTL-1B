CXX ?= c++
CXXFLAGS ?= -Wall -Wextra -Wpedantic -O3 -std=c++17 -fPIC

all: _patch.so

_patch.so: patch.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

.PHONY: all
