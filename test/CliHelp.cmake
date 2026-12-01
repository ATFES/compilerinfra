foreach(flag IN ITEMS -h --help)
  # Invalid configuration would fail if the driver tried to open the compiler.
  execute_process(COMMAND "${CLI}" --configuration invalid-json "${flag}"
    RESULT_VARIABLE status OUTPUT_VARIABLE out ERROR_VARIABLE err)
  string(FIND "${out}" "Usage: ${CLI} [--layout|--inspect|--doctor|--exit NAME" prefix)
  if(NOT status EQUAL 0 OR NOT prefix EQUAL 0 OR NOT err STREQUAL "")
    message(FATAL_ERROR "${flag}: status=${status}, stdout=${out}, stderr=${err}")
  endif()
endforeach()
