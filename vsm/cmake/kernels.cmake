# Kernels are written in CasADi and compiled when the library is built.

set(engine ${CMAKE_CURRENT_LIST_DIR}/../engine)
add_library(kernel_generator OBJECT ${engine}/generate.cpp ${engine}/kernel.cpp)
target_include_directories(kernel_generator PUBLIC ${engine})
target_link_libraries(kernel_generator PUBLIC casadi::casadi)
target_compile_features(kernel_generator PUBLIC cxx_std_20)

# add_compiled_kernels(<target> <file.cpp> ...)
#
# Compile the kernels that each file defines, with their Jacobians, into <target>, which can
# then include `<file>.h`.
function(add_compiled_kernels target)
  set(generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
  file(MAKE_DIRECTORY ${generated})
  foreach(file IN LISTS ARGN)
    cmake_path(GET file STEM name)
    add_executable(generate_${name} ${file})
    target_link_libraries(generate_${name} PRIVATE kernel_generator)
    add_custom_command(
      OUTPUT ${generated}/${name}.c ${generated}/${name}.h
      COMMAND generate_${name} ${name}
      WORKING_DIRECTORY ${generated}
      COMMENT "Generating the kernels of ${file}")
    target_sources(${target} PRIVATE ${generated}/${name}.c ${generated}/${name}.h)
    set_source_files_properties(${generated}/${name}.c PROPERTIES COMPILE_OPTIONS "-ffast-math")
  endforeach()
  target_include_directories(${target} PUBLIC ${generated})
endfunction()
