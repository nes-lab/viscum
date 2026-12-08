# ============================================================
# Viscum library: on-device prediction + offline training.
# Exports its targets to the build tree (viscumTargets.cmake):
#
#   cmake -S viscum -B build/viscum && cmake --build build/viscum
# ============================================================

cmake_minimum_required(VERSION 3.13)
project(viscum C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_library(MATH_LIB m)
add_compile_options(-Wall -Wextra -Wpedantic)

# ---------------- On-device library: motif detection and prediction ----------------
include(viscum.cmake)
add_library(viscum STATIC ${VISCUM_SOURCES})
target_include_directories(viscum PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(MATH_LIB)
    target_link_libraries(viscum PUBLIC ${MATH_LIB})
endif()

# ---------------- Training and export (offline only) ----------------
add_library(viscum_training STATIC
    viscum_training.c
    viscum_export.c
)
target_link_libraries(viscum_training PUBLIC viscum)

export(TARGETS viscum viscum_training NAMESPACE viscum::
       FILE ${CMAKE_BINARY_DIR}/viscumTargets.cmake)
