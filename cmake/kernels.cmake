# Kernels are written in CasADi and compiled when the library is built.

add_library(symawe_kernel_generator OBJECT kernels/generate.cpp kernels/kernel.cpp)
target_include_directories(symawe_kernel_generator PUBLIC kernels)
target_link_libraries(symawe_kernel_generator PUBLIC casadi::casadi)
target_compile_features(symawe_kernel_generator PUBLIC cxx_std_20)

# symawe_add_kernels(<target> <file.cpp> ...)
#
# Compile the kernels that each file defines, with their Jacobians, into <target>, which can
# then include `<file>.h`.
function(symawe_add_kernels target)
  set(generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
  file(MAKE_DIRECTORY ${generated})
  foreach(file IN LISTS ARGN)
    cmake_path(GET file STEM name)
    add_executable(generate_${name} ${file})
    target_link_libraries(generate_${name} PRIVATE symawe_kernel_generator)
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
