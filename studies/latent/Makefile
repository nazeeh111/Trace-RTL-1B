CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic -fPIC
all: _codebook.so
_codebook.so: codebook.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@.next $< && mv $@.next $@
.PHONY: all
