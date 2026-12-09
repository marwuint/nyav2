nyav2app_sources = files(
  'encode_file.cpp',
  'ivf_writer.cpp',
  'reconstruction_writer.cpp',
  'y4m_reader.cpp',
)
nyav2app = static_library(
  'nyav2app',
  nyav2app_sources,
  dependencies: nyav2_dep,
)
nyav2app_dep = declare_dependency(
  link_with: nyav2app,
  include_directories: include_directories('.'),
  dependencies: nyav2_dep,
)

nyav2enc_exe = executable(
  'nyav2enc',
  files('main.cpp'),
  dependencies: nyav2app_dep,
)

executable(
  'nyav2-kernel-bench',
  files('kernel_bench.cpp'),
  dependencies: nyav2_dep,
)
