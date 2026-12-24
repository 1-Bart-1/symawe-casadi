# Use baremodule to shave off a few KB from the serialized `.ji` file
baremodule vortex_step_method_jll
using Base
using Base: UUID
import JLLWrappers

JLLWrappers.@generate_main_file_header("vortex_step_method")
JLLWrappers.@generate_main_file("vortex_step_method", Base.UUID("0fc75a40-6f17-5007-b4d9-6bb8dc4abad5"))
end  # module vortex_step_method_jll
