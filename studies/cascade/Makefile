CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -fPIC -Wall -Wextra
PYTHON ?= python3

all: _recourse.so _synthesize.so _probe.so

_probe.so: synthesize.cpp probe.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ probe.cpp

_synthesize.so: synthesize.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

_recourse.so: recourse.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

check: all
	$(PYTHON) check_codes.py
	$(PYTHON) check_chart.py
	$(PYTHON) check_flow.py
	$(PYTHON) check_energy.py

.PHONY: all check

