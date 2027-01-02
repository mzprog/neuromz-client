# neuromz-client — the NeuroMZ command layer: every command of the `neuromz` program as a C library
# (include/neuromz_client.h), for the CLI and any other program.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build                     build/libneuromz_client.a, and the tests
#   ctest --test-dir build                  the layer's tests (-DNMZ_SERVER=PATH: against that server too)
#   cmake --build build --target sanitize   ASan + UBSan build in build-san/, then its tests (GCC/Clang)
#
# The library and the protocol come from one of three places, as for neuromz-cli:
#   default                      FetchContent from GitHub of NMZ_LIBRARY_REF and NMZP_REF (full SHAs on their
#                                2.3.0-dev: update them with a change the layer needs)
#   -DNMZ_LOCAL_PATH=../neuromz -DNMZP_LOCAL_PATH=../neuromz-protocol   local checkouts
#   a parent project             that has made the targets neuromz::neuromz and nmzp::nmzp already (the CLI)
cmake_minimum_required(VERSION 3.21)
project(neuromz_client VERSION 2.0.0 DESCRIPTION "The NeuroMZ command layer" LANGUAGES C)

# the version string (X.Y.Z-dev between releases; every new NeuroMZ repository first releases as 2.0.0)
set(NMZC_VERSION_STRING "2.0.0-dev")
if(NOT NMZC_VERSION_STRING MATCHES "^${PROJECT_VERSION}(-|$)")
  message(FATAL_ERROR "NMZC_VERSION_STRING (${NMZC_VERSION_STRING}) does not match VERSION ${PROJECT_VERSION}")
endif()

set(NMZC_TOP_LEVEL ${PROJECT_IS_TOP_LEVEL})
if(NMZC_TOP_LEVEL)
  set(NMZ_LIBRARY_REF "dc955c89cff0756fde88f2e6c2cac131c1db5f9b" CACHE STRING
      "Commit of the NeuroMZ library fetched from GitHub (a full SHA on its 2.3.0-dev; a branch or tag to try one)")
  set(NMZ_LIBRARY_REPO "https://github.com/mzprog/neuromz.git" CACHE STRING "Git URL of the NeuroMZ library")
  set(NMZ_LOCAL_PATH "" CACHE PATH "A local checkout of the library instead (e.g. ../neuromz)")
  set(NMZP_REF "df70517c0e9dd2b14a468aac963a0e8dd6b2e60b" CACHE STRING
      "Commit of neuromz-protocol fetched from GitHub (a full SHA on its 2.3.0-dev; a branch or tag to try one)")
  set(NMZP_REPO "https://github.com/mzprog/neuromz-protocol.git" CACHE STRING "Git URL of neuromz-protocol")
  set(NMZP_LOCAL_PATH "" CACHE PATH "A local checkout of neuromz-protocol instead (e.g. ../neuromz-protocol)")
  set(NMZ_SERVER "" CACHE FILEPATH "A neuromz-server program for the tests' server part (else skipped)")
  option(NMZ_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
  option(NMZ_OPENMP "Multi-threaded CPU kernels in the library (OpenMP, when the compiler has it)" ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
endif()
option(NMZC_WERROR "Treat compiler warnings in the layer as errors" ON)

# flags for this project's code
add_library(nmzc_flags INTERFACE)
if(MSVC)
  target_compile_options(nmzc_flags INTERFACE /W4 /wd4244 /wd4267 /wd4305 /utf-8 $<$<BOOL:${NMZC_WERROR}>:/WX>)
  target_compile_definitions(nmzc_flags INTERFACE _CRT_SECURE_NO_WARNINGS)
  if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(nmzc_flags INTERFACE /clang:-ffp-contract=off)
  endif()
else()
  target_compile_options(nmzc_flags INTERFACE -Wall -Wextra -pedantic -Wshadow -Wstrict-prototypes
                                              -Wmissing-prototypes -Wvla -ffp-contract=off
                                              $<$<BOOL:${NMZC_WERROR}>:-Werror>)
endif()
if(NMZC_TOP_LEVEL AND NMZ_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "NMZ_SANITIZE is for GCC/Clang")
  endif()
  set(NMZ_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_compile_options(${NMZ_SAN_FLAGS} -O1 -g) # the library too
  add_link_options(${NMZ_SAN_FLAGS})
endif()

# ------------------------------------------------------------- the library and the protocol
function(nmzc_shallow ref out) # a commit SHA cannot be fetched shallowly
  if(ref MATCHES "^[0-9a-f]+$")
    set(${out} FALSE PARENT_SCOPE)
  else()
    set(${out} TRUE PARENT_SCOPE)
  endif()
endfunction()
if(NOT TARGET neuromz::neuromz)
  if(NMZ_LOCAL_PATH)
    get_filename_component(_lib "${NMZ_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
    message(STATUS "NeuroMZ library: local checkout ${_lib}")
    add_subdirectory("${_lib}" _deps/neuromz-local)
  else()
    include(FetchContent)
    message(STATUS "NeuroMZ library: ${NMZ_LIBRARY_REPO} at ${NMZ_LIBRARY_REF}")
    nmzc_shallow("${NMZ_LIBRARY_REF}" _shallow)
    FetchContent_Declare(neuromz GIT_REPOSITORY "${NMZ_LIBRARY_REPO}" GIT_TAG "${NMZ_LIBRARY_REF}" GIT_SHALLOW ${_shallow})
    FetchContent_MakeAvailable(neuromz)
  endif()
endif()
if(NOT TARGET nmzp::nmzp)
  if(NMZP_LOCAL_PATH)
    get_filename_component(_proto "${NMZP_LOCAL_PATH}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
    message(STATUS "NeuroMZ protocol: local checkout ${_proto}")
    add_subdirectory("${_proto}" _deps/neuromz-protocol-local)
  else()
    include(FetchContent)
    message(STATUS "NeuroMZ protocol: ${NMZP_REPO} at ${NMZP_REF}")
    nmzc_shallow("${NMZP_REF}" _shallow)
    FetchContent_Declare(neuromz_protocol GIT_REPOSITORY "${NMZP_REPO}" GIT_TAG "${NMZP_REF}" GIT_SHALLOW ${_shallow})
    FetchContent_MakeAvailable(neuromz_protocol)
  endif()
endif()

# ------------------------------------------------------------- the layer
# The presets shipped with the commands (`new --preset`): presets/*.preset, built into shipped_presets.c
file(GLOB NMZC_PRESETS CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/presets/*.preset)
list(SORT NMZC_PRESETS)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${NMZC_PRESETS})
set(_presets_c "/* generated by CMakeLists.txt from presets/NAME.preset: the presets shipped with the layer */\n")
string(APPEND _presets_c "#include \"client.h\"\n\nconst nmzci_shipped_preset nmzci_shipped_presets[] = {\n")
foreach(_p ${NMZC_PRESETS})
  get_filename_component(_name ${_p} NAME_WE)
  file(READ ${_p} _text)
  string(REPLACE "\\" "\\\\" _text "${_text}")
  string(REPLACE "\"" "\\\"" _text "${_text}")
  string(REPLACE "\r" "" _text "${_text}")
  string(REPLACE "\n" "\\n\"\n     \"" _text "${_text}")
  string(APPEND _presets_c "    {\"${_name}\",\n     \"${_text}\"},\n")
endforeach()
string(APPEND _presets_c "    {NULL, NULL}};\n")
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/shipped_presets.c CONTENT "${_presets_c}" @ONLY)

add_library(neuromz_client STATIC
    src/ctx.c src/options.c src/commands.c src/cmd_show.c src/cmd_generate.c src/cmd_train.c src/cmd_new.c
    src/cmd_seq.c src/cmd_chat.c src/device.c src/remote.c src/remote_config.c src/remote_data.c src/remote_ask.c src/remote_run.c
    src/cmd_server.c src/cmd_delete.c src/cmd_vocab.c src/cmd_steps.c src/cmd_explore.c src/cmd_plan.c src/cmd_collect.c src/cmd_system.c src/util.c src/duration.c src/line.c src/platform.c src/json.c src/print.c
    ${CMAKE_CURRENT_BINARY_DIR}/shipped_presets.c)
add_library(neuromz_client::neuromz_client ALIAS neuromz_client)
set_target_properties(neuromz_client PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_include_directories(neuromz_client PUBLIC ${PROJECT_SOURCE_DIR}/include
                                          PRIVATE ${PROJECT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(neuromz_client PUBLIC neuromz::neuromz nmzp::nmzp PRIVATE nmzc_flags)
target_compile_definitions(neuromz_client PRIVATE NMZC_VERSION="${NMZC_VERSION_STRING}" NMZC_BUILDING)
if(WIN32)
  target_link_libraries(neuromz_client PUBLIC shell32)
else()
  find_package(Threads REQUIRED) # (a context's lock: two threads may call into one context)
  target_link_libraries(neuromz_client PUBLIC Threads::Threads)
endif()
# the layer's build id (nmzc_build()): the git short SHA of this source and the build date
find_package(Git QUIET)
set(NMZC_LAYER_ID_H ${CMAKE_CURRENT_BINARY_DIR}/generated/nmzc_layer_build_id.h)
add_custom_target(nmzc_layer_build_id
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DOUT=${NMZC_LAYER_ID_H} -DPREFIX=NMZC_LAYER "-DGIT=${GIT_EXECUTABLE}"
          -P ${PROJECT_SOURCE_DIR}/cmake/build_id.cmake
  BYPRODUCTS ${NMZC_LAYER_ID_H} VERBATIM)
add_dependencies(neuromz_client nmzc_layer_build_id)
include(GNUInstallDirs)
install(TARGETS neuromz_client ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/neuromz_client.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# ------------------------------------------------------------------- tests
if(NMZC_TOP_LEVEL)
  enable_testing()
  add_executable(client_test tests/client_test.c)
  set_target_properties(client_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
  target_link_libraries(client_test PRIVATE neuromz_client nmzc_flags)
  if(NOT WIN32)
    target_link_libraries(client_test PRIVATE pthread)
  endif()
  add_test(NAME client COMMAND client_test --server "${NMZ_SERVER}")
  if(NMZP_LOCAL_PATH) # the pin is the commit of the protocol this is built and tested with
    add_test(NAME protocol_pin COMMAND ${CMAKE_COMMAND} -DREF=${NMZP_REF} -DCHECKOUT=${_proto}
             -P ${PROJECT_SOURCE_DIR}/cmake/protocol_pin.cmake)
  endif()
  set_tests_properties(client PROPERTIES TIMEOUT 900)
  if(NMZ_SANITIZE)
    set_property(TEST client APPEND PROPERTY ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1" "UBSAN_OPTIONS=print_stacktrace=1"
                 "OMP_TOOL=disabled")
  endif()
  if(NOT MSVC AND NOT NMZ_SANITIZE)
    add_custom_target(sanitize
        COMMAND ${CMAKE_COMMAND} -S ${PROJECT_SOURCE_DIR} -B ${PROJECT_SOURCE_DIR}/build-san -DCMAKE_BUILD_TYPE=Debug
                -DNMZ_SANITIZE=ON -DNMZ_OPENMP=${NMZ_OPENMP} -DNMZ_LOCAL_PATH=${NMZ_LOCAL_PATH}
                -DNMZ_LIBRARY_REF=${NMZ_LIBRARY_REF} -DNMZP_REF=${NMZP_REF} -DNMZP_LOCAL_PATH=${NMZP_LOCAL_PATH}
                -DNMZ_SERVER=${NMZ_SERVER} -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        COMMAND ${CMAKE_COMMAND} --build ${PROJECT_SOURCE_DIR}/build-san
        COMMAND ${CMAKE_CTEST_COMMAND} --test-dir ${PROJECT_SOURCE_DIR}/build-san --output-on-failure
        USES_TERMINAL COMMENT "ASan + UBSan build and tests in build-san/")
  endif()
endif()
