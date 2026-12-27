# Run a program with the arguments after it. On Windows its path starts with the folders of
# `library` and of the compiler, whose C++ runtime another program's on the path may not equal.
function(add_program_test name library program)
  add_test(NAME ${name} COMMAND ${program} ${ARGN})
  if(WIN32)
    get_filename_component(compiler_folder ${CMAKE_CXX_COMPILER} DIRECTORY)
    set_tests_properties(${name} PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:${compiler_folder};PATH=path_list_prepend:$<TARGET_FILE_DIR:${library}>")
  endif()
endfunction()
