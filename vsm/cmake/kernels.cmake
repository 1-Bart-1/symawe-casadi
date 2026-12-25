# Kernels are written in CasADi and compiled when the library is built.

set(engine ${CMAKE_CURRENT_LIST_DIR}/../engine)
if(NOT VSM_KERNEL_SOURCES)
  add_library(kernel_generator OBJECT ${engine}/generate.cpp ${engine}/kernel.cpp)
  target_include_directories(kernel_generator PUBLIC ${engine})
  target_link_libraries(kernel_generator PUBLIC casadi::casadi)
  target_compile_features(kernel_generator PUBLIC cxx_std_20)
  add_custom_target(kernel_sources)
  set(beside_casadi)
  if(WIN32) # a program finds the compiler's C++ library and CasADi's by the path, in this order
    cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH compiler_folder)
    set(beside_casadi ${CMAKE_COMMAND} -E env
      --modify PATH=path_list_prepend:${compiler_folder}
      --modify PATH=path_list_append:$<TARGET_FILE_DIR:casadi::casadi>)
  endif()
endif()

# add_compiled_kernels(<target> <file.cpp> ...)
#
# Compile the kernels that each file defines, with their Jacobians, into <target>, which can
# then include `<file>.h`. Their code is generated here, by the target `kernel_sources` alone
# where wanted, or taken from the folder VSM_KERNEL_SOURCES.
function(add_compiled_kernels target)
  set(generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
  if(VSM_KERNEL_SOURCES)
    set(generated ${VSM_KERNEL_SOURCES})
  endif()
  file(MAKE_DIRECTORY ${generated})
  set(parts 6) # files the kernels of each are shared out over, to compile side by side
  math(EXPR last_part "${parts} - 1")
  foreach(file IN LISTS ARGN)
    cmake_path(GET file STEM name)
    set(sources)
    foreach(part RANGE ${last_part})
      list(APPEND sources ${generated}/${name}_${part}.c)
    endforeach()
    if(NOT VSM_KERNEL_SOURCES)
      add_executable(generate_${name} ${file})
      target_link_libraries(generate_${name} PRIVATE kernel_generator)
      add_custom_command(
        OUTPUT ${sources} ${generated}/${name}.h
        COMMAND ${beside_casadi} $<TARGET_FILE:generate_${name}> ${name} ${parts}
        DEPENDS generate_${name}
        WORKING_DIRECTORY ${generated}
        COMMENT "Generating the kernels of ${file}")
      add_custom_target(${name}_kernel_sources DEPENDS ${sources} ${generated}/${name}.h)
      add_dependencies(kernel_sources ${name}_kernel_sources)
    endif()
    target_sources(${target} PRIVATE ${sources} ${generated}/${name}.h)
    set_source_files_properties(${sources} PROPERTIES COMPILE_OPTIONS "-ffast-math")
  endforeach()
  target_include_directories(${target} PUBLIC ${generated})
endfunction()
