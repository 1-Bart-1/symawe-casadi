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
  set(parts 6) # files the kernels of each are shared out over, to compile side by side
  math(EXPR last_part "${parts} - 1")
  foreach(file IN LISTS ARGN)
    cmake_path(GET file STEM name)
    add_executable(generate_${name} ${file})
    target_link_libraries(generate_${name} PRIVATE kernel_generator)
    set(sources)
    foreach(part RANGE ${last_part})
      list(APPEND sources ${generated}/${name}_${part}.c)
    endforeach()
    add_custom_command(
      OUTPUT ${sources} ${generated}/${name}.h
      COMMAND generate_${name} ${name} ${parts}
      DEPENDS generate_${name}
      WORKING_DIRECTORY ${generated}
      COMMENT "Generating the kernels of ${file}")
    target_sources(${target} PRIVATE ${sources} ${generated}/${name}.h)
    set_source_files_properties(${sources} PROPERTIES COMPILE_OPTIONS "-ffast-math")
  endforeach()
  target_include_directories(${target} PUBLIC ${generated})
endfunction()
