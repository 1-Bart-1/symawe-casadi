# Install the library as its archive holds it into `prefix`, and build the `example` with the
# package found there.
file(REMOVE_RECURSE ${prefix})
foreach(command
    "--install;${build};--component;library;--prefix;${prefix}"
    "-S;${example};-B;${prefix}/example;-DCMAKE_PREFIX_PATH=${prefix}"
    "--build;${prefix}/example")
  execute_process(COMMAND ${CMAKE_COMMAND} ${command} COMMAND_ERROR_IS_FATAL ANY)
endforeach()
foreach(file lib/libsymawe_casadi.so example/libown_laws.so)
  if(NOT EXISTS ${prefix}/${file})
    message(FATAL_ERROR "${file} is missing")
  endif()
endforeach()
