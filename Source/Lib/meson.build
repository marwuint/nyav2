nyav2_inc = include_directories('.', '../API')

x86_64_v3_args = ['-mavx2', '-mbmi', '-mbmi2', '-mfma', '-mlzcnt', '-mmovbe', '-mf16c', '-mpopcnt']
simd_levels = {
  'x86_64': {
    'avx2': x86_64_v3_args,
    'avx512': x86_64_v3_args + ['-mavx512f', '-mavx512bw', '-mavx512cd', '-mavx512dq', '-mavx512vl'],
  },
  'aarch64': {
    'neon': [],
    'sve2': ['-march=armv9-a+sve2'],
  },
  'riscv64': {
    'rvv': ['-march=rv64gcv'],
  },
}

simd_arch = 'none'
if get_option('simd') and simd_levels.has_key(host_machine.cpu_family())
  simd_arch = host_machine.cpu_family()
endif

nyav2_sources = []
foreach arch, levels : simd_levels
  foreach level, args : levels
    set_variable('nyav2_' + level + '_sources', [])
  endforeach
endforeach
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
nyav2_level_libraries = {}
if simd_arch != 'none'
  foreach level, args : simd_levels[simd_arch]
    level_sources = get_variable('nyav2_' + level + '_sources')
    if level_sources.length() > 0
      level_library = static_library(
        'nyav2_' + level,
        level_sources,
        include_directories: nyav2_inc,
        cpp_args: args,
      )
      nyav2_simd += level_library
      nyav2_level_libraries += {level: level_library}
    endif
  endforeach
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
