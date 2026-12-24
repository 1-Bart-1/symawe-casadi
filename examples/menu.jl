# Choose an example to run.

using REPL.TerminalMenus

examples = ["hanging_mass", "catenary_line", "pulley", "saddle_form", "airbag",
            "inflated_beam_fit", "tube_formulations", "coupled_2plate_kite",
            "coupled_2plate_kite_linear_vsm", "coupled_tether_deflection",
            "coupled_linearize", "cosine_steering_trajectory", "heading_gate",
            "vsm_linearization", "sam_tutorial", "custom_tape_winch", "backend_scaling",
            "cold_start"]

"""Ask which of the `examples` to run until none is chosen; the last one's result."""
function example_menu()
    result = nothing
    while true
        choice = request("\nChoose an example to run, or `q` to quit: ",
                         RadioMenu([examples; "quit"]; pagesize=20))
        choice in eachindex(examples) || return result
        result = include(joinpath(@__DIR__, examples[choice] * ".jl"))
        result isa Nothing || display(result)
    end
end

isinteractive() && example_menu()
