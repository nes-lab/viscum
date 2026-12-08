# ============================================================
# Minimal demo: training on a synthetic power signal (read_power in main.c), then streaming prediction.
# Needs the Viscum library built:
#
#   cmake -S viscum -B build/viscum && cmake --build build/viscum
#   cmake -S demo -B build/demo && cmake --build build/demo
#   ./build/demo/main                   # from the project root, no argument
# ============================================================

cmake_minimum_required(VERSION 3.13)
project(viscum_demo C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # for the editor (.vscode/c_cpp_properties.json)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Import the targets of the Viscum library from its build tree
get_filename_component(PROJECT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)
set(VISCUM_BUILD_DIR ${PROJECT_ROOT}/build/viscum CACHE PATH "Build tree of the Viscum library")
if(NOT EXISTS ${VISCUM_BUILD_DIR}/viscumTargets.cmake)
    message(FATAL_ERROR "no Viscum library in ${VISCUM_BUILD_DIR}: build it first "
                        "(cmake -S viscum -B build/viscum && cmake --build build/viscum)")
endif()
include(${VISCUM_BUILD_DIR}/viscumTargets.cmake)

add_executable(main main.c)
target_link_libraries(main PRIVATE viscum::viscum_training)
target_include_directories(main PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})  # config_demo.h
target_compile_options(main PRIVATE -Wall -Wextra -Wpedantic)
