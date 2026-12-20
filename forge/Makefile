CXX ?= c++
TRACEFLAGS = -O3 -std=c++17 -mpopcnt -fPIC -shared
.PHONY: all check check-lp
all: order/libcoordinates.so choice/libdividend.so relation/libmismatch.so choice/libdemand.so relation/suffix.so order/orders.so factor/oracle.so phase/cover.so relation/contract.so relation/terminal.so libdiagram.so lift/front.so recover/sample.so recover/libtutor.so recover/libcofactor.so

recover/sample.so: recover/sample.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

recover/lib%.so: recover/%.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

check: all
	python3 recover/tutor.py
	python3 relation/check.py
	python3 relation/check_observe.py
	python3 relation/check_ripple.py
	python3 relation/check_set.py
	python3 relation/check_switch.py
	python3 relation/check_mismatch.py
	python3 relation/check_repair.py
	python3 relation/check_forecast.py
	python3 relation/check_support.py
	python3 relation/check_arbiter.py
	python3 relation/check_relay.py
	python3 relation/check_exact.py
	python3 relation/check_suffix.py
	python3 relation/check_triangle.py
	python3 relation/check_bridge.py
	python3 relation/check_sheets.py
	python3 relation/check_rect.py
	python3 relation/check_encoding.py
	python3 relation/check_crosscut.py
	python3 choice/check_bundles.py
	python3 choice/check_demand.py
	python3 choice/check_dividend.py
	python3 prefix/check_scan.py
	python3 factor/check_factor.py
	python3 order/check_order.py
	python3 order/check_coordinates.py
	python3 phase/virtual.py
	python3 phase/check_fields.py
	python3 phase/check_posterior.py
	python3 phase/check_cohort.py
	python3 evaluation/check_gate.py
	python3 evaluation/check_defaults.py
	python3 evaluation/check_measure.py
	python3 evaluation/check_panel.py
	python3 opponent/check_editor.py
	python3 check_procedural.py
	python3 check_dialect.py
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

factor/oracle.so: factor/oracle.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

order/libcoordinates.so: order/coordinates.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

order/orders.so: order/orders.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

relation/suffix.so: relation/suffix.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

choice/libdemand.so: choice/demand.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

relation/libmismatch.so: relation/mismatch.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

choice/libdividend.so: choice/dividend.cpp
	$(CXX) $(TRACEFLAGS) $< -o $@

check-lp: all
	python3 choice/check_lp.py
