CXX ?= c++
CXXFLAGS ?= -O3 -fPIC -Wall -Wextra -std=c++17

all: _basis.so _optimum.so _signals.so

_basis.so: basis.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

_optimum.so: optimum.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

_signals.so: signals.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

.PHONY: all
