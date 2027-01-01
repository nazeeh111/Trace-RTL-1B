CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fPIC -fno-fast-math -Wall -Wextra -Wpedantic
SOURCES = observable_solver.py witness.inc ../forest/record.py ../forest/sink.inc ../forest/collect.inc ../grafts/packed256.cpp ../outcomes/scout.cpp ../outcomes/drive.cpp
.PHONY: all
all: _paths.so _align.so _guide.so _exchange.so
_paths.so: $(SOURCES)
	python3 observable_solver.py >paths.build.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared paths.build.cpp && mv $@.building $@
	python3 -c 'from pathlib import Path; Path("paths.build.cpp").unlink()'
_align.so: assignment.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared $< && mv $@.building $@
_guide.so: $(SOURCES) guided_solver.py plans.inc
	python3 guided_solver.py >guide.build.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared guide.build.cpp && mv $@.building $@
	python3 -c 'from pathlib import Path; Path("guide.build.cpp").unlink()'
_exchange.so: exchange.cpp
	$(CXX) $(CXXFLAGS) -o $@.building -shared $< && mv $@.building $@
