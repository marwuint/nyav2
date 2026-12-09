cmake_minimum_required(VERSION 3.28)
project(Nyav2 VERSION 0.0.0 LANGUAGES C CXX ASM_NASM)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

include(cmake/Toolchain.cmake)

add_subdirectory(Source/Lib)
add_subdirectory(Source/App)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(test)
endif()

include(cmake/Lint.cmake)
