#!/bin/sh
# Fly the V3 kite against the SymbolicAWEModels.jl run in tests/data/v3, trim its wing with
# the CasADi VSM and time the model as it grows, then print the timing table and draw the
# figures into <out_dir> (default results).
#
#     sh scripts/reproduce.sh [out_dir]
#
# It fills the table's Python column only. The Julia columns come from reference/julia/fly_v3.jl
# and profile_v3.jl, and the Julia scaling curves join the figure where
# reference/julia/scaling.jl has written its tables into <out_dir>/scaling. The "Python
# before" column comes from scripts/fly_v3.py and profile_v3.py on a checkout of main.
set -eu
out=${1:-results}
data=tests/data/v3
python scripts/fly_v3.py "$data" "$out/v3"
python scripts/plot_v3_flight.py "$out/v3/v3_flight.npz" "$out/v3_flight.png"
python scripts/profile_v3.py "$data" "$out/v3/split_python.json"
python scripts/plot_profile.py "$out/v3_profile.png" "Python=$out/v3/split_python.json"
python scripts/timing_table.py \
    "Python=$out/v3/v3_timing_python.json,$out/v3/split_python.json"
python scripts/trim_v3_wing.py "$data" "$out/v3"
python scripts/scaling.py "$data/v3_structure.yml" "$data/v3_settings.yml" "$out/scaling" \
    lines 1 3 10 30 100
python scripts/scaling.py "$data/v3_structure.yml" "$data/v3_settings.yml" "$out/scaling" \
    kites 1 10 100 150
python scripts/scaling.py "$data/v3_beam_structure.yml" "$data/v3_settings.yml" \
    "$out/scaling" beam 1 4 16 32 64 80
python scripts/plot_scaling.py "$out/scaling" "$out/scaling.png"
