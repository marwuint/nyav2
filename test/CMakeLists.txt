add_executable(bit_writer_test bit_writer_test.cpp)
target_link_libraries(bit_writer_test PRIVATE nyav2)
target_include_directories(bit_writer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME bit_writer COMMAND bit_writer_test)

# Kernel-level oracle tests against the AVM reference (AV2 reference decoder code).
set(NYAV2_AVM_DIR "../av2-ref/avm" CACHE PATH "AVM reference checkout (built)")
if(EXISTS "${NYAV2_AVM_DIR}/build/config/avm_config.h")
  add_subdirectory(oracle)
else()
  message(STATUS "AVM oracle tests disabled: no built AVM at ${NYAV2_AVM_DIR}")
endif()
