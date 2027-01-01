# shellcheck shell=bash
# Sourced in the root of the checkout: `inputs`, the paths that the libraries are built from.
mapfile -t inputs < <(cat deps/sources.txt; sed 's|^|vsm/|' vsm/deps/sources.txt)
inputs+=(bin/build_libraries deps vsm/deps Project.toml vsm/Project.toml)
