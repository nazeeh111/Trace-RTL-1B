CXX ?= c++
TRACEFLAGS = -O3 -std=c++17 -mpopcnt -fPIC -shared
.PHONY: all check
all: libdiagram.so lift/front.so recover/sample.so recover/libtutor.so recover/libcofactor.so

recover/sample.so: recover/sample.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

recover/lib%.so: recover/%.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

check: all
	python3 recover/tutor.py
	python3 checks.py
	python3 check_diagram.py

lift/front.so: lift/front.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

libdiagram.so: diagram.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@
