
# CoreX ships its CUDA-compatible runtime and math libraries under lib64.
find_library(ILUVATAR_RUNTIME_LIBRARY NAMES cudart HINTS "${COREX_PATH}/lib64" "${COREX_PATH}/lib" REQUIRED)
find_library(ILUVATAR_BLAS_LIBRARY NAMES cublas HINTS "${COREX_PATH}/lib64" "${COREX_PATH}/lib" REQUIRED)

file(GLOB ILUVATAR_DEVICE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.cu"
)
# The compiler default (ivcore11) is rejected at kernel launch on a TG-V200
# with "invalid device function"; that card executes ivcore20 code. Other CoreX
# cards pass their own value, e.g. ivcore11 for 天垓150 and 智铠.
set(ILUVATAR_CUDA_ARCH "ivcore20" CACHE STRING "CoreX GPU architecture passed to --cuda-gpu-arch")

# CoreX compiles CUDA-compatible sources in clang's ivcore mode, so device
# sources are built by the host C++ rule with the same compiler as the framework.
if(ILUVATAR_DEVICE_SOURCES)
  set(ILUVATAR_COMPILE_OPTIONS
    -x ivcore
    "--cuda-path=${COREX_PATH}"
    "--cuda-gpu-arch=${ILUVATAR_CUDA_ARCH}"
    -Wno-unknown-cuda-version
  )
  set_source_files_properties(${ILUVATAR_DEVICE_SOURCES} PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "${ILUVATAR_COMPILE_OPTIONS}"
  )
endif()

set(ILUVATAR_BACKEND_SOURCES
  src/backend.cc
  src/runtime/iluvatar_guard_impl.cc
  src/runtime/iluvatar_runtime_common.cc
  src/kernels/common/gemm.cc
  ${ILUVATAR_DEVICE_SOURCES}
)

add_library(infini_train_backend_iluvatar STATIC ${ILUVATAR_BACKEND_SOURCES})
add_library(InfiniTrain::Backend::Iluvatar ALIAS infini_train_backend_iluvatar)

target_include_directories(infini_train_backend_iluvatar
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${INFINITRAIN_SOURCE_DIR}"
    "${COREX_PATH}/include"
)

target_link_libraries(infini_train_backend_iluvatar PUBLIC
  InfiniTrain::infini_train
  ${ILUVATAR_RUNTIME_LIBRARY}
  ${ILUVATAR_BLAS_LIBRARY}
)

# Static registries in InfiniTrain and its CPU kernel library are discovered by
# global initialization. Executables should link this target so those objects
# are retained even when no ordinary symbol references them directly.
add_library(infini_train_backend_iluvatar_executable INTERFACE)
add_library(InfiniTrain::Backend::IluvatarExecutable ALIAS
  infini_train_backend_iluvatar_executable)
target_link_libraries(infini_train_backend_iluvatar_executable INTERFACE
  "-Wl,--start-group"
  "-Wl,--whole-archive"
  infini_train
  infini_train_cpu_kernels
  infini_train_backend_iluvatar
  "-Wl,--no-whole-archive"
  "-Wl,--end-group"
)

if(BUILD_TEST)
  if(NOT COMMAND infini_train_add_privateuse1_test_suites)
    message(FATAL_ERROR
      "The selected InfiniTrain revision does not provide PrivateUse1 test suites. "
      "Update INFINITRAIN_SOURCE_DIR or the pinned submodule revision.")
  endif()

  # The target suffix and CTest label identify this provider; execution still
  # uses the backend-neutral PrivateUse1 device and GTest prefix.
  block(SCOPE_FOR VARIABLES)
    # InfiniTrain v0.7.0 resolves common test sources via PROJECT_SOURCE_DIR.
    # Scope that path to InfiniTrain while creating its provider test targets.
    set(PROJECT_SOURCE_DIR "${INFINITRAIN_SOURCE_DIR}")
    infini_train_add_privateuse1_test_suites(
      BACKEND_NAME ${INFINITRAIN_BACKEND}
      DEVICE_INDEX 0
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
      BACKEND_HEADER "infini_train_iluvatar/backend.h"
      BACKEND_REGISTRAR infini_train::iluvatar::RegisterBackend
      TEST_TIMEOUT 300
      RUN_SERIAL
    )

    infini_train_add_test(
      test_iluvatar_runtime
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_runtime.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_runtime PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )

    infini_train_add_test(
      test_iluvatar_gemm
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_gemm.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_gemm PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )

    infini_train_add_test(
      test_iluvatar_linear
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_linear.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_linear PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )

    infini_train_add_test(
      test_iluvatar_matmul
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_matmul.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )

    infini_train_add_test(
      test_iluvatar_fp32_training
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_fp32_training.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_fp32_training PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )

    infini_train_add_test(
      test_iluvatar_embedding
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_embedding.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_embedding PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )

    infini_train_add_test(
      test_iluvatar_layernorm
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_layernorm.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_layernorm PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )

    infini_train_add_test(
      test_iluvatar_softmax
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_softmax.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )

    infini_train_add_test(
      test_iluvatar_cross_entropy
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_cross_entropy.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )

    infini_train_add_test(
      test_iluvatar_elementwise
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_elementwise.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )

    infini_train_add_test(
      test_iluvatar_transform
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_transform.cc"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )

    # Exercise the scalar device templates directly, including low-precision
    # types that the FP32 elementwise compute path would otherwise bypass.
    set_source_files_properties(tests/test_iluvatar_kernel_helper.cu PROPERTIES
      LANGUAGE CXX
      COMPILE_OPTIONS "${ILUVATAR_COMPILE_OPTIONS}"
    )
    infini_train_add_test(
      test_iluvatar_kernel_helper
      SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_iluvatar_kernel_helper.cu"
      LABELS ${INFINITRAIN_BACKEND}
      TEST_TIMEOUT 300
      RUN_SERIAL
      BINARY_REGISTRATION
      SKIP_DEFAULT_FRAMEWORK_LINK
      TEST_MAIN_TARGET infini_train_test_main_${INFINITRAIN_BACKEND}
      LINK_LIBRARIES InfiniTrain::Backend::IluvatarExecutable
    )
    target_include_directories(test_iluvatar_kernel_helper PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${COREX_PATH}/include"
    )
  endblock()
endif()
