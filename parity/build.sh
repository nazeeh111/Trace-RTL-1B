#!/bin/sh
set -eu
c++ -O3 -std=c++17 -mpopcnt teacher.cpp -o teacher
c++ -O3 -std=c++17 -mpopcnt -shared -fPIC teacher.cpp -o features.so
