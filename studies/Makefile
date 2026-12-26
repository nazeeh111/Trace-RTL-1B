CXX ?= c++
FLAGS = -std=c++17 -O3 -Wall -Wextra -fno-strict-aliasing -fPIC -shared
PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: all primary check check-training check-cover check-expert check-delivery
all: primary cover/reprice.so cover/_paths.so cover/_crossover.so cover/_demand.so expert/_charge.so expert/_fibers.so

primary:
	$(MAKE) -C ../forge all

cover/reprice.so: cover/reprice.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

cover/_%.so: cover/%.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

expert/_charge.so: expert/charge.cpp ../forge/relation/suffix.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

expert/_fibers.so: expert/fibers.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

check-cover: all
	$(PYTHON) cover/check.py 160
	$(PYTHON) cover/check_invent.py 192
	$(PYTHON) cover/supply.py 96

check-expert: all
	$(PYTHON) expert/cell_labels.py
	$(PYTHON) expert/fibers.py
	$(PYTHON) expert/check_spectrum.py
	$(PYTHON) expert/trial_report.py

check-delivery: all
	$(PYTHON) cover/artifacts.py
	$(PYTHON) cover/check_delivery.py

check: check-cover check-expert check-delivery

check-training: all
	test -f "$(LESSONS)"
	$(PYTHON) cover/demand.py "$(LESSONS)" --size 64
	$(PYTHON) cover/paths.py "$(LESSONS)" --test 96
	$(PYTHON) cover/check_pins.py "$(LESSONS)"
	$(PYTHON) cover/crossover.py "$(LESSONS)" --test
