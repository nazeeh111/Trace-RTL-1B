# Lock electrically clean gates only during blanket slew sizing.
# Each pass can add new violation drivers to an unlocked set.
set drivers {}
for {set sweep 0} {$sweep<4} {incr sweep} {
  report_check_types -max_slew -max_capacitance -violators -digits 6 -no_line_splits > electrical.rpt
  set f [open electrical.rpt r]
  set n 0
  while {[gets $f line]>=0} {
    if {[regexp {^\s*(\S+)/\S+\s+.*\(VIOLATED\)} $line -> inst]} {
      dict set drivers $inst 1
      incr n
    }
  }
  close $f
  if {$n==0} {break}
  set protect {}
  foreach inst [get_cells *] {
    if {![dict exists $drivers [get_property $inst full_name]]} {lappend protect $inst}
  }
  puts [format "pass %d drivers %d frozen %d" $sweep [dict size $drivers] [llength $protect]]
  if {[llength $protect]} {set_dont_touch $protect}
  repair_design -slew_margin 10 -cap_margin 10
  if {[llength $protect]} {unset_dont_touch $protect}
  estimate_parasitics -placement
}
