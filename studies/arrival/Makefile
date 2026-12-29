CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -fPIC
all: _path.so
_path.so: path.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@.next $< && mv $@.next $@
.PHONY: all
