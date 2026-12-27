# From CAD mesh to aerodynamic model

[`obj_to_yaml`](@ref VortexStepMethod.ObjAdapter.obj_to_yaml) turns a 3D `.obj` mesh of a wing into the files a [`Wing`](@ref VortexStepMethod.Wing) is read from: airfoils, polars, and a `geometry.yaml` that ties them together.

```mermaid
flowchart TD
    mesh[".obj mesh"] -->|"1. slice"| cloud["raw points: membrane, ribs, spars"]
    cloud -->|"2. shrink-wrap"| contour["closed airfoil contour"]
    contour -->|"3. Kulfan weights"| neuralfoil["NeuralFoil"]
    contour -->|"3. coordinates"| xfoil["XFoil"]
    neuralfoil -->|"4. write"| files["airfoils, polars, pressure, geometry.yaml"]
    xfoil --> files
    files --> wing["Wing(geometry.yaml)"]
```

## 1. Slice

[`perpendicular_sections`](@ref VortexStepMethod.ObjAdapter.perpendicular_sections) spreads `n_sections` stations evenly over the span and cuts the mesh square to the local span. A cut along a fixed plane would stretch the airfoils of a curved tip. Each slice is a cloud of points with the leading and trailing edge of its station; that of a ram-air kite also holds the ribs, spars and seams the plane crosses.

## 2. Shrink-wrap

[`shrink_wrap`](@ref VortexStepMethod.AirfoilAero.shrink_wrap), set up by [`ShrinkWrap`](@ref VortexStepMethod.AirfoilAero.ShrinkWrap), makes one closed airfoil of that cloud. It rolls a ball of radius `min_concave_radius` around the outside, which bridges what it cannot enter, and offsets the polygon through the points it touches by `clearance`. The nodes crowd at both edges and wherever the contour turns. Both backends analyse this contour, and it is the one written to the `.dat` file.

## 3. Polars

`aero_solver` chooses the backend:

- [`NeuralFoilSolver`](@ref VortexStepMethod.AirfoilAero.NeuralFoilSolver), the default, fits Kulfan's class-shape weights to the contour with [`fit_kulfan_parameters`](@ref VortexStepMethod.AirfoilAero.fit_kulfan_parameters) and evaluates a neural network that was trained on XFoil. It is fast, answers at every angle and gives an `analysis_confidence` with its coefficients.
- [`XFoilSolver`](@ref VortexStepMethod.AirfoilAero.XFoilSolver) runs XFoil on the contour, and needs the package Xfoil in the environment. It is slower and does not converge at every angle; those points are `NaN`. The contour is paneled well as it is, so `repanel` is `false` by default.

With the same transition settings and Reynolds number the two agree within NeuralFoil's own accuracy.

A `delta_range` adds deflections of the trailing edge as a second axis. [`deform_section`](@ref VortexStepMethod.AirfoilAero.deform_section) turns the trailing edge about a crease and wraps and fits the result again. The chord then runs to the deflected trailing edge, so a deflected section is a cambered one.

## 4. Write

For the airfoil `j`, in `output_dir`:

- `airfoils/{j}.dat`: the wrapped airfoil; `{j}_raw.dat` the points it was wrapped around
- `airfoils/{j}_d{tag}.dat`: each deflected shape, the tag in degrees with `m` for minus and `p` for the decimal point, as in `_dm3` and `_d2p5`
- `polars/{j}.csv`: coefficients over `alpha`, or over `alpha` and `delta`
- `pressure/{j}_cp.csv`, `pressure/{j}_cf.csv`: pressure and friction coefficients at each node of the contour
- `geometry.yaml`: edges of the sections and the files above. `geometry_path` puts it elsewhere.

`table_format=:arrow` writes the tables in binary, a third of the size and about ten times faster to load. An existing `geometry.yaml` is reused, its tables converted where `table_format` differs, unless `force=true`.

A tip that ends in a point has no airfoil. The outermost stations stop at the last slice with a chord, and `wingtip_distance` moves them further inboard. A slice whose wrap is much thicker than the others takes the airfoil of its nearest neighbour, and a warning says so.
