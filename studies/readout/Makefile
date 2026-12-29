CXX ?= c++
CXXFLAGS ?= -Wall -Wextra -Wpedantic -O3 -std=c++17 -fPIC

all: _expand.so _project.so

_expand.so: expand.cpp ../weave/contracts.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

.PHONY: all

_project.so: project.cpp expand.cpp ../weave/contracts.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@
