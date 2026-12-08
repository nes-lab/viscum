# ============================================================
# Common setup of the host applications (prepare, downstream), included after project(): C11, Release by default, project folders, HOST_WARNINGS, and host_import_viscum() for the prebuilt library.
# ============================================================

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # for the editor (.vscode/c_cpp_properties.json)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(PROJECT_ROOT ${CMAKE_CURRENT_LIST_DIR}/../.. ABSOLUTE)
set(VISCUM_DIR ${PROJECT_ROOT}/viscum)        # Viscum library
set(SHARED_DIR ${PROJECT_ROOT}/eval/shared)   # code shared with the device
set(COMMON_DIR ${PROJECT_ROOT}/eval/host/common)  # code shared by the host applications
set(TARGET_DIR ${PROJECT_ROOT}/eval/target)   # device application

set(HOST_WARNINGS -Wall -Wextra -Wpedantic)

# Import viscum::viscum(_training) from VISCUM_BUILD_DIR (built first).
macro(host_import_viscum)
    set(VISCUM_BUILD_DIR ${PROJECT_ROOT}/build/viscum CACHE PATH "Build tree of the Viscum library")
    if(NOT EXISTS ${VISCUM_BUILD_DIR}/viscumTargets.cmake)
        message(FATAL_ERROR "no Viscum library in ${VISCUM_BUILD_DIR}: build it first "
                            "(cmake -S viscum -B build/viscum && cmake --build build/viscum)")
    endif()
    include(${VISCUM_BUILD_DIR}/viscumTargets.cmake)
endmacro()
