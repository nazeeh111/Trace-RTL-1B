read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog gate_mapped.v
link_design top
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 6
report_worst_slack -max -digits 6
