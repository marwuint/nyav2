# `cmake --build build --target lint` (check) / `format` (rewrite in place).
file(GLOB_RECURSE NYAV2_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/Source/*.cpp ${CMAKE_SOURCE_DIR}/Source/*.hpp ${CMAKE_SOURCE_DIR}/Source/*.h
  ${CMAKE_SOURCE_DIR}/test/*.cpp ${CMAKE_SOURCE_DIR}/test/*.hpp)
file(GLOB_RECURSE NYAV2_TIDY_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_SOURCE_DIR}/Source/*.cpp ${CMAKE_SOURCE_DIR}/test/*.cpp)
list(FILTER NYAV2_TIDY_SOURCES EXCLUDE REGEX "/oracle/")

find_program(CLANG_FORMAT clang-format)
find_program(CLANG_TIDY clang-tidy)
if(CLANG_FORMAT)
  add_custom_target(format
    COMMAND ${CLANG_FORMAT} -i ${NYAV2_SOURCES}
    COMMENT "clang-format (in place)" VERBATIM)
  add_custom_target(lint-format
    COMMAND ${CLANG_FORMAT} --dry-run -Werror ${NYAV2_SOURCES}
    COMMENT "clang-format (check)" VERBATIM)
endif()
if(CLANG_TIDY)
  # GCC-only flags are unknown to clang; tidy runs on a filtered compile database.
  add_custom_target(lint-tidy
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/tidy
    COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/filter_compile_commands.py
      ${CMAKE_BINARY_DIR}/compile_commands.json ${CMAKE_BINARY_DIR}/tidy/compile_commands.json
    COMMAND ${CLANG_TIDY} -p ${CMAKE_BINARY_DIR}/tidy --quiet
      --extra-arg=-Wno-unknown-warning-option
      ${NYAV2_TIDY_SOURCES}
    COMMENT "clang-tidy" VERBATIM)
endif()
if(CLANG_FORMAT AND CLANG_TIDY)
  add_custom_target(lint DEPENDS lint-format lint-tidy)
endif()
