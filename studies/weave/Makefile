CXX ?= c++
CXXFLAGS ?= -O3 -fPIC -Wall -Wextra -pedantic -std=c++17

all: _contracts.so

_contracts.so: contracts.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

.PHONY: all
