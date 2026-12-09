nyav2_inc = include_directories('.', '../API')

nyav2 = static_library(
  'nyav2',
  files(
    'Bitstream/bit_writer.cpp',
    'Globals/version.cpp',
  ),
  include_directories: nyav2_inc,
)

nyav2_dep = declare_dependency(
  link_with: nyav2,
  include_directories: nyav2_inc,
)
