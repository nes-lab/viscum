# Energy environment: env/env_${VISCUM_ENV}.h, trace eval/data/${VISCUM_ENV}.csv.
# Chosen by prepare (-DVISCUM_ENV=<name>); downstream and the device take the exported one (viscum_model_flags.cmake, included before this file).
if(NOT DEFINED VISCUM_ENV)
    set(VISCUM_ENV jogging_0 CACHE STRING "Energy environment: eval/shared/env/env_<name>.h")
endif()
if(NOT EXISTS ${CMAKE_CURRENT_LIST_DIR}/env/env_${VISCUM_ENV}.h)
    message(FATAL_ERROR "unknown energy environment ${VISCUM_ENV}: no eval/shared/env/env_${VISCUM_ENV}.h")
endif()
set(ENV_DEFINITIONS
    ENV_NAME="${VISCUM_ENV}"
    ENV_HEADER="env/env_${VISCUM_ENV}.h"
)
