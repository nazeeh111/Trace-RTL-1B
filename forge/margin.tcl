# Evaluate the predicted load of every driver using the same Liberty
# limit as OpenSTA. Preserve headroom for detours, vias and RCX.
set outputs [get_pins -hierarchical * -filter "direction == output"]
set redirection {> loads.rpt}
sta::parse_redirect_args redirection
foreach pin $outputs {sta::report_capacitance_limit_short $pin NULL max}
sta::redirect_file_end
set f [open loads.rpt r]
set count 0
while {[gets $f line]>=0} {
  if {[regexp {^\s*(\S+)/\S+\s+([0-9.]+)\s+([0-9.]+)\s+} $line -> inst limit observed]} {
    if {$limit > 0 && $observed > 0.87*$limit} {dict set drivers $inst 1}
    incr count
  }
}
close $f
if {$count==0} {error "No load predictions"}
puts [format "checked %d driver loads" $count]
