CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -fPIC -Wall -Wextra -Wpedantic

all: _cover.so _packed.so

_cover.so: cover.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

.PHONY: all

_packed.so: packed256.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@.next $< && mv $@.next $@
