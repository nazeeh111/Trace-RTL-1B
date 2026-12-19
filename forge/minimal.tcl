# On this pinned library, first try one drive step per violating cell.
# New upstream loads can trigger another sweep. A final unrestricted
# repair handles max-size cells and nets that still require buffers.
for {set sweep 0} {$sweep<9} {incr sweep} {
  report_check_types -max_slew -max_capacitance -violators -digits 6 -no_line_splits > electrical.rpt
  set f [open electrical.rpt r]
  set drivers {}
  while {[gets $f line]>=0} {
    if {[regexp {^\s*(\S+)/\S+\s+.*\(VIOLATED\)} $line -> inst]} {
      dict set drivers $inst 1
    }
  }
  close $f
  if {![dict size $drivers]} {break}
  set changed 0
  foreach name [lsort [dict keys $drivers]] {
    set obj [get_cells -quiet $name]
    if {[llength $obj]!=1} {continue}
    if {![regexp {^(.+_X)([0-9]+)$} [get_property $obj ref_name] -> stem size]} {continue}
    set alternatives {}
    foreach gate [get_lib_cells -quiet */$stem*] {
      dict set alternatives [get_property $gate name] $gate
    }
    foreach label [lsort -dictionary [dict keys $alternatives]] {
      set candidate [dict get $alternatives $label]
      set cell [get_property $candidate name]
      if {![regexp {^(.+_X)([0-9]+)$} $cell -> prefix drive]} {continue}
      if {$prefix eq $stem && $drive>$size} {
        replace_cell $obj $candidate
        incr changed
        break
      }
    }
  }
  puts [format "pass %d drivers %d changed %d" $sweep [dict size $drivers] $changed]
  if {!$changed || $sweep==8} {
    repair_design -slew_margin 10 -cap_margin 10
    estimate_parasitics -placement
    break
  }
  estimate_parasitics -placement
}
