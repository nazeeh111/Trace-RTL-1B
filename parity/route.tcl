initialize_floorplan -die_area {0 0 64 64} -core_area {3 3 61 61} -site FreePDK45_38x28_10R_NP_162NW_34O
source make_tracks.tcl
source setRC.tcl
set_routing_layers -signal metal2-metal9
set_global_routing_layer_adjustment metal2-metal9 0.25
buffer_ports
place_pins -hor_layers metal3 -ver_layers metal2
global_placement -density 0.40
detailed_placement
check_placement -verbose
global_route
detailed_route -output_drc drc.rpt -droute_end_iter 12
if {![design_is_routed]} {error "incomplete routing"}
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file rcx_patterns.rules
write_spef routed.spef
report_design_area
write_verilog routed.v
