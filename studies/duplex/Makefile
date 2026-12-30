CXX ?= c++
CXXFLAGS ?= -Wall -Wextra -Wpedantic -O3 -std=c++17 -fPIC

all: _spectrum.so _hinge.so _formulas _trident.so _residual.so _optimism.so _postings.so _projection.so _signs.so _anatomy.so _forked _focus.so

_spectrum.so: spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

.PHONY: all

_hinge.so: hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_formulas: formulas.cpp
	$(CXX) $(CXXFLAGS) $< -o $@.building && mv $@.building $@

_trident.so: trident.cpp hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_residual.so: residual.cpp trident.cpp hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_optimism.so: optimism.cpp residual.cpp trident.cpp hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_postings.so: postings.cpp trident.cpp hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_projection.so: projection.cpp hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_signs.so: signs.cpp hinge.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_anatomy.so: anatomy.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@

_forked: forked.cpp formulas.cpp
	$(CXX) $(CXXFLAGS) $< -o $@.building && mv $@.building $@

_focus.so: focus.cpp spectrum.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@.building && mv $@.building $@
