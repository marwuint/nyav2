# GCC 17 only. Contracts need -fcontracts, so fail early on anything older.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
  message(FATAL_ERROR "nyav2 requires GCC >= 16 (developed on GCC 17); found "
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
endif()

option(NYAV2_SANITIZE "Build with ASan + UBSan" OFF)
option(NYAV2_CONTRACTS "Evaluate contracts (enforce|observe|ignore via NYAV2_CONTRACT_MODE)" ON)
set(NYAV2_CONTRACT_MODE enforce CACHE STRING "enforce | observe | ignore | quick_enforce")

# Flags every first-party target gets. No exceptions, no RTTI.
add_library(nyav2_options INTERFACE)
target_compile_features(nyav2_options INTERFACE cxx_std_26)
target_compile_options(nyav2_options INTERFACE
  -fno-exceptions
  -fno-rtti
  -Wall
  -Wextra
  -Wpedantic
  -Wconversion
  -Wsign-conversion
  -Wshadow
  -Wold-style-cast
  -Wnull-dereference
  -Wdouble-promotion
  -Wformat=2
  -Wimplicit-fallthrough
  -Wcast-qual
  -Wundef
  -Werror
  -U_FORTIFY_SOURCE # Gentoo predefines it; -fhardened would then redefine it
  -fhardened
  -Wno-hardened # -fhardened warns at -O0 that _FORTIFY_SOURCE is off
  -D_GLIBCXX_ASSERTIONS
)
if(NYAV2_CONTRACTS)
  target_compile_definitions(nyav2_options INTERFACE NYAV2_HAS_CONTRACTS=1)
  target_compile_options(nyav2_options INTERFACE
    -fcontracts
    -fcontract-evaluation-semantic=${NYAV2_CONTRACT_MODE}
  )
  target_link_options(nyav2_options INTERFACE -fcontracts)
endif()
if(NYAV2_SANITIZE)
  target_compile_options(nyav2_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(nyav2_options INTERFACE -fsanitize=address,undefined)
endif()
