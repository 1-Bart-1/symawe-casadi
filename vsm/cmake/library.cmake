# self_contained(<target> <prefix>)
#
# Link the shared library <target> with the compiler's own libraries inside it, exporting only
# the names that begin with <prefix>, so that it needs and meets nothing where it is loaded.
function(self_contained target prefix)
  target_link_options(${target} PRIVATE -static-libstdc++ -static-libgcc)
  set(exports ${CMAKE_CURRENT_BINARY_DIR}/${target}.exports)
  if(WIN32) # exports what its header marks
    target_link_options(${target} PRIVATE -static)
  elseif(APPLE)
    file(WRITE ${exports} "_${prefix}*\n")
    target_link_options(${target} PRIVATE LINKER:-exported_symbols_list,${exports})
  else()
    file(WRITE ${exports} "{ global: ${prefix}*; local: *; };\n")
    target_link_options(${target} PRIVATE
      LINKER:--version-script=${exports} LINKER:--no-undefined)
  endif()
endfunction()
