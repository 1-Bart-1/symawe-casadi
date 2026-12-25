# Delete what the examples generate from CAD meshes, so that they generate it anew.
data_dir = joinpath(dirname(@__DIR__), "data")
for generated in ("ram_air_kite/polars_xfoil", "ram_air_kite/polars_neuralfoil",
        "TUDELFT_V3_KITE/generated_neuralfoil")
    rm(joinpath(data_dir, generated); force=true, recursive=true)
end
