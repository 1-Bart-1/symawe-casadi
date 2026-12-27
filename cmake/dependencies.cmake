# What reads the documents, taken from the system where it is installed.
include(FetchContent)

FetchContent_Declare(ryml
  URL https://github.com/biojppm/rapidyaml/releases/download/v0.10.0/rapidyaml-0.10.0-src.tgz
  URL_HASH SHA256=54eb1050789809a26c780f80857b7668a5b3123405d6514a65d733e4292c690b
  SYSTEM EXCLUDE_FROM_ALL FIND_PACKAGE_ARGS)
FetchContent_MakeAvailable(ryml)
