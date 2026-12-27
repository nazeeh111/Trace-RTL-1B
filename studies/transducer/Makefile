CXX ?= c++
CXXFLAGS ?= -O3 -fPIC -Wall -Wextra -std=c++17
PYTHON ?= python3

all: _decoder.so

_decoder.so: decoder.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<

check: all
	$(PYTHON) check_states.py
	$(PYTHON) test_teacher.py
	$(PYTHON) test_supply.py results/manifest.json.gz --model future=results/medium42/int8.safetensors --end 12

.PHONY: all check
