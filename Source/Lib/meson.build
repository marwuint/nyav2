nyav2_inc = include_directories('.', '../API')

nyav2_sources = []
nyav2_avx2_sources = []
nyav2_avx512_sources = []
foreach module : [
  'Globals',
  'Common',
  'Dsp',
  'Bitstream',
  'Entropy',
  'Transform',
  'Quant',
  'Intra',
  'Filter',
  'Inter',
  'Nn',
  'Runtime',
  'Kernel',
  'Codec',
  'Pipeline',
]
  subdir(module)
endforeach

nyav2_simd = []
if host_machine.cpu_family() == 'x86_64'
  avx2_args = ['-mavx2', '-mbmi', '-mbmi2', '-mfma', '-mlzcnt', '-mmovbe', '-mf16c', '-mpopcnt']
  nyav2_avx2 = static_library(
    'nyav2_avx2',
    nyav2_avx2_sources,
    include_directories: nyav2_inc,
    cpp_args: avx2_args,
  )
  nyav2_simd += nyav2_avx2

  avx512_args = avx2_args + ['-mavx512f', '-mavx512bw', '-mavx512cd', '-mavx512dq', '-mavx512vl']
  nyav2_avx512 = static_library(
    'nyav2_avx512',
    nyav2_avx512_sources,
    include_directories: nyav2_inc,
    cpp_args: avx512_args,
  )
  nyav2_simd += nyav2_avx512
endif

nyav2 = static_library(
  'nyav2',
  nyav2_sources,
  include_directories: nyav2_inc,
  link_whole: nyav2_simd,
)

nyav2_dep = declare_dependency(
  link_with: nyav2,
  include_directories: nyav2_inc,
)
