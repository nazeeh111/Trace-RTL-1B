CXX ?= c++
TRACEFLAGS = -O3 -std=c++17 -mpopcnt -fPIC -shared
.PHONY: all check
all: phase/cover.so relation/contract.so relation/terminal.so libdiagram.so lift/front.so recover/sample.so recover/libtutor.so recover/libcofactor.so

recover/sample.so: recover/sample.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

recover/lib%.so: recover/%.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

check: all
	python3 recover/tutor.py
	python3 relation/check.py
	python3 relation/check_observe.py
	python3 phase/virtual.py
	python3 phase/check_fields.py
	python3 checks.py
	python3 check_diagram.py

lift/front.so: lift/front.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

libdiagram.so: diagram.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

relation/terminal.so: relation/terminal.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

relation/contract.so: relation/contract.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

phase/cover.so: phase/cover.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@
