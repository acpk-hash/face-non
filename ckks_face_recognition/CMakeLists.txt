cmake_minimum_required(VERSION 3.10)
project(ckks_face_match CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── OpenFHE ──────────────────────────────────────────────────────────
find_package(OpenFHE CONFIG REQUIRED)
if(OpenFHE_FOUND)
    message(STATUS "OpenFHE Version: ${BASE_OPENFHE_VERSION}")
    message(STATUS "OpenFHE include: ${OpenFHE_INCLUDE}")
    message(STATUS "OpenFHE libdir:  ${OpenFHE_LIBDIR}")
else()
    message(FATAL_ERROR "OpenFHE not found")
endif()

set(CMAKE_CXX_FLAGS "${OpenFHE_CXX_FLAGS}")
include_directories(${OpenFHE_INCLUDE})
include_directories(${OpenFHE_INCLUDE}/third-party/include)
include_directories(${OpenFHE_INCLUDE}/core)
include_directories(${OpenFHE_INCLUDE}/pke)
include_directories(${OpenFHE_INCLUDE}/binfhe)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

link_directories(${OpenFHE_LIBDIR})
set(OpenFHE_LIBS OPENFHEpke OPENFHEcore OPENFHEbinfhe)

# ── Build targets ────────────────────────────────────────────────────
add_executable(ckks_face_bench src/ckks_face_bench.cpp)
target_link_libraries(ckks_face_bench ${OpenFHE_LIBS})

add_executable(ckks_param_sweep src/ckks_param_sweep.cpp)
target_link_libraries(ckks_param_sweep ${OpenFHE_LIBS})

# CKKS-Ultra: depth=1, Hoisted BSGS GES, no Sign, Hybrid DOTE
add_executable(ckks_ultra_bench src/ckks_ultra_bench.cpp)
target_link_libraries(ckks_ultra_bench ${OpenFHE_LIBS})
