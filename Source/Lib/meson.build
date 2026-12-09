nyav2_inc = include_directories('.', '../API')

nyav2_sources = []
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

nyav2 = static_library(
  'nyav2',
  nyav2_sources,
  include_directories: nyav2_inc,
)

nyav2_dep = declare_dependency(
  link_with: nyav2,
  include_directories: nyav2_inc,
)
