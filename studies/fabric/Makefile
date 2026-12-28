CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC
all: _mesh.so _projection.so
_projection.so: projection.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@.new $< && mv $@.new $@
_mesh.so: mesh.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<


.PHONY: all
