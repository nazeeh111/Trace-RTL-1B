CXX ?= c++
CXXFLAGS ?= -O3 -fPIC -Wall -Wextra -std=c++17

all: _trees.so

_trees.so: trees.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

.PHONY: all
