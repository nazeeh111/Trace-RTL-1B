CXX ?= c++
FLAGS = -std=c++17 -O3 -Wall -Wextra -fno-strict-aliasing -fPIC -shared
PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1

.PHONY: all primary check check-training check-cover check-expert check-delivery
all: primary cover/reprice.so cover/_paths.so cover/_crossover.so cover/_demand.so expert/_charge.so expert/_fibers.so expert/_twin.so expert/_phase.so expert/_lifetime.so expert/_portfolio.so expert/_cofactor.so expert/_racer_native.so expert/_author.so expert/_frontier_native.so expert/_dominance.so steering/_steer.so steering/_factors.so steering/_extract.so steering/_assign.so steering/_links.so steering/_inventory.so steering/_swap_eval.so steering/_analog.so

primary:
	$(MAKE) -C ../forge all

cover/reprice.so: cover/reprice.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

cover/_%.so: cover/%.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

expert/_charge.so: expert/charge.cpp ../forge/relation/suffix.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

expert/_twin.so: expert/twin.cpp ../forge/relation/suffix.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

cover/_rapid.so: cover/rapid.cpp
	$(CXX) $(FLAGS) -ffp-contract=off $(RAPID_ARCH) $< -o $@.part && mv $@.part $@

expert/_lifetime.so: expert/phase.cpp
expert/_dominance.so: expert/lifetime.cpp expert/phase.cpp
steering/_%.so: steering/%.cpp
	$(CXX) $(FLAGS) -ffp-contract=off -o $@.part $< && mv $@.part $@
expert/_portfolio.so: expert/lifetime.cpp expert/phase.cpp

expert/_frontier_native.so: expert/cofactor.cpp

expert/_author.so: expert/cofactor.cpp expert/racer_native.cpp expert/portfolio.cpp expert/lifetime.cpp expert/phase.cpp

expert/_cofactor.so expert/_racer_native.so expert/_author.so expert/_frontier_native.so: expert/_%.so: expert/%.cpp
	$(CXX) $(FLAGS) -ffp-contract=off $(RAPID_ARCH) $< -o $@.part && mv $@.part $@

expert/_%.so: expert/%.cpp
	$(CXX) $(FLAGS) $< -o $@.part && mv $@.part $@

check-cover: all
	$(PYTHON) cover/check.py 160
	$(PYTHON) cover/check_invent.py 192
	$(PYTHON) cover/supply.py 96

check-expert: all
	$(PYTHON) expert/cell_labels.py
	$(PYTHON) expert/fibers.py
	$(PYTHON) expert/twins.py
	$(PYTHON) expert/phase.py
	$(PYTHON) expert/check_lifetime.py
	$(PYTHON) expert/portfolio.py
	$(PYTHON) expert/cofactor.py
	$(PYTHON) expert/racer_run.py --test
	$(PYTHON) expert/author.py
	$(PYTHON) expert/depth_trial.py
	$(PYTHON) expert/check_spectrum.py
	$(PYTHON) expert/trial_report.py

check-delivery: all
	$(PYTHON) cover/artifacts.py
	$(PYTHON) cover/check_delivery.py

check: check-cover check-expert check-delivery

check-training: all cover/_rapid.so
	test -f "$(LESSONS)"
	$(PYTHON) cover/demand.py "$(LESSONS)" --size 64
	$(PYTHON) cover/paths.py "$(LESSONS)" --test 96
	$(PYTHON) cover/check_pins.py "$(LESSONS)"
	$(PYTHON) cover/crossover.py "$(LESSONS)" --test
	$(PYTHON) cover/sprint.py "$(LESSONS)"
