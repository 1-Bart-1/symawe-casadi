# Test Data Organization

This directory contains organized test data for the VortexStepMethod.jl test suite.

## Running Tests

You can run tests in different ways:
```bash
# Run all tests
julia --project=test test/runtests.jl
```
```bash
# Run the files whose names contain an argument
julia --project=test test/runtests.jl test_solver yaml_geometry
```
## Adding New Test Data

When adding test data for a new source module:

1. Create test files in the appropriate module directory under `test/`
2. Add any required data files (YAML, CSV) in the same directory
3. Use `test_data_path()` helper function to access files with proper paths
4. Follow the existing naming conventions


## Structure

What a solve has to give is tested in C++, in `../tests/interface`; here is what this package adds.

A directory per part of the package, with the data its tests read beside them:

- `library/`: what goes to the compiled solver and back, and `src/panel_aerodynamics.jl`
  against it
- `body_aerodynamics/`, `panel/`, `wing_geometry/`, `yaml_geometry/`, `settings/`, `solver/`:
  the files of the same name in `src/`
- `airfoil_aero/`, `obj_adapter/`, `surfplan/`, `ram_geometry/`: airfoils and geometry files
- `plotting/`: the Makie extension
- `test_data_utils.jl`, `utils.jl`: shared helpers
