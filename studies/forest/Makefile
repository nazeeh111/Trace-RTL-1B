CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fPIC -fno-fast-math -Wall -Wextra -Wpedantic
SOURCES = record.py sink.inc collect.inc ../grafts/packed256.cpp ../outcomes/scout.cpp ../outcomes/drive.cpp

.PHONY: all
all: _capture.so _cost.so _cutmap.so

_capture.so: $(SOURCES)
	python3 record.py >_capture.build.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared _capture.build.cpp && mv $@.building $@
	python3 -c 'from pathlib import Path; Path("_capture.build.cpp").unlink()'


_cost.so: cost_source.py record.py ../expert/phase.cpp
	python3 cost_source.py >_cost.build.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared _cost.build.cpp && mv $@.building $@
	python3 -c 'from pathlib import Path; Path("_cost.build.cpp").unlink()'

_cutmap.so: cutmap.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared $< && mv $@.building $@
