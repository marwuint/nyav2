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

# The C API (Source/API/nyav2.h) as a shared library, for programs such as FFmpeg.
nyav2_symbols = files('library_api.map')
libnyav2 = shared_library(
  'nyav2',
  files('library_api.cpp'),
  dependencies: nyav2app_dep,
  link_args: [
    '-Wl,--version-script=' + nyav2_symbols[0].full_path(),
    '-Wl,--undefined=nyav2_version',
  ],
  link_depends: nyav2_symbols,
  gnu_symbol_visibility: 'hidden',
  version: meson.project_version(),
  install: true,
)
install_headers(files('../API/nyav2.h'))
import('pkgconfig').generate(
  libnyav2,
  name: 'nyav2',
  description: 'nyav2 AV2 encoder',
)
