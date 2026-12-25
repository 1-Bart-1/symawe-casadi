# self_contained(<target>)
#
# Link the shared library <target> with the compiler's own libraries inside it and without
# the names of what it is linked from, so that it needs nothing where it is loaded.
function(self_contained target)
  target_link_options(${target} PRIVATE -static-libstdc++ -static-libgcc)
  if(WIN32)
    target_link_options(${target} PRIVATE -static LINKER:--exclude-libs,ALL)
  elseif(NOT APPLE)
    target_link_options(${target} PRIVATE LINKER:--exclude-libs,ALL LINKER:--no-undefined)
  endif()
endfunction()
