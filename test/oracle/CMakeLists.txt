# Compiles AVM's own bit-writer source and checks our implementation against it.
add_library(avm_bitwriter STATIC
  ${NYAV2_AVM_DIR}/avm_dsp/bitwriter_buffer.c
  ${NYAV2_AVM_DIR}/avm/src/avm_integer.c
)
target_include_directories(avm_bitwriter PUBLIC ${NYAV2_AVM_DIR} ${NYAV2_AVM_DIR}/build)
target_compile_options(avm_bitwriter PRIVATE -w)

add_executable(avm_bit_writer_oracle avm_bit_writer_oracle.cpp)
target_link_libraries(avm_bit_writer_oracle PRIVATE nyav2 avm_bitwriter)
target_include_directories(avm_bit_writer_oracle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_test(NAME oracle_bit_writer COMMAND avm_bit_writer_oracle)
