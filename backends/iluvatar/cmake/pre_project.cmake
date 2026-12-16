set(COREX_PATH "$ENV{COREX_HOME}" CACHE PATH "Path to the Iluvatar CoreX SDK")
if(NOT COREX_PATH)
  set(COREX_PATH "/usr/local/corex")
endif()

set(_ILUVATAR_CXX_COMPILER "${COREX_PATH}/bin/clang++")
if(NOT EXISTS "${_ILUVATAR_CXX_COMPILER}")
  message(FATAL_ERROR
    "The CoreX compiler was not found at ${_ILUVATAR_CXX_COMPILER}. "
    "Set COREX_HOME or pass -DCOREX_PATH=<sdk-root>.")
endif()

# A compiler can only be selected before the first project() call. Respect an
# explicit toolchain/compiler supplied by an embedding project.
if(NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "${COREX_PATH}/bin/clang" CACHE FILEPATH "CoreX C compiler")
endif()
if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${_ILUVATAR_CXX_COMPILER}" CACHE FILEPATH "CoreX C++ compiler")
endif()
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Configure only the InfiniTrain subtree selected by this provider. The provider
# owns the device runtime, so the framework's built-in CUDA and NCCL backends
# stay off.
set(USE_CUDA OFF)
set(USE_NCCL OFF)
set(BUILD_SHARED_LIBS OFF)

unset(_ILUVATAR_CXX_COMPILER)
