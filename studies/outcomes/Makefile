CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic -fPIC -march=native -fno-fast-math

.PHONY: all
all: _scout.so _drive.so

_scout.so: scout.cpp ../grafts/packed256.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@.building $< && mv $@.building $@

_drive.so: drive.cpp scout.cpp ../grafts/packed256.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@.building $< && mv $@.building $@
