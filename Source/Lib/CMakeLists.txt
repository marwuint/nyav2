add_library(nyav2 STATIC
  Globals/version.cpp
  Bitstream/bit_writer.cpp
)
target_include_directories(nyav2
  PUBLIC ${CMAKE_SOURCE_DIR}/Source/API
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
target_include_directories(nyav2 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(nyav2 PUBLIC nyav2_options)
