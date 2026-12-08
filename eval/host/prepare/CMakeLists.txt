# ============================================================
# Host application: training, device export, evaluation.
# Needs the viscum library built first:
#   cmake -S viscum -B build/viscum && cmake --build build/viscum
#   cmake -S eval/host/prepare -B build/prepare [-DVISCUM_ENV=<name>] && cmake --build build/prepare
#   ./build/prepare/main                # from the project root: reads eval/data/,
#                                       # writes eval/out/<env>/prepare/ and eval/target/data/
# ============================================================

cmake_minimum_required(VERSION 3.13)
project(viscum_prepare C)

include(${CMAKE_CURRENT_SOURCE_DIR}/../host.cmake)   # C11, folders, warnings, host_import_viscum
host_import_viscum()
include(${SHARED_DIR}/environment.cmake)          # energy environment

add_executable(main
    main.c
    train.c
    export.c
    eval.c
    pretasks.c
    baselines_fit.c
    nn_fit.c
    snapshot.c
    ${COMMON_DIR}/trace.c
    ${COMMON_DIR}/report.c
    ${COMMON_DIR}/model_runtime.c
    ${SHARED_DIR}/metrics.c
    ${SHARED_DIR}/baselines.c
    ${SHARED_DIR}/tasks.c
)
target_link_libraries(main PRIVATE viscum::viscum_training)
target_include_directories(main PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}             # config_prepare.h
    ${COMMON_DIR}
    ${SHARED_DIR}
)
target_compile_definitions(main PRIVATE ${ENV_DEFINITIONS})
target_compile_options(main PRIVATE ${HOST_WARNINGS})
