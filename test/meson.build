fs = import('fs')

test_dep = declare_dependency(
  include_directories: include_directories('.'),
  dependencies: nyav2app_dep,
)

avm_dir = get_option('avm_dir')
if avm_dir == ''
  avm_dir = fs.parent(meson.project_source_root()) / 'av2-ref/avm'
endif
avm_lib = avm_dir / 'build/libavm.a'
if fs.exists(avm_lib)
  avm_oracle_dep = declare_dependency(
    include_directories: include_directories(
      avm_dir,
      avm_dir / 'build',
      is_system: true,
    ),
    link_args: [
      avm_lib,
      '-lm',
      '-lpthread',
      '-Wl,--unresolved-symbols=ignore-in-object-files',
      '-Wl,--no-warnings',
    ],
    dependencies: test_dep,
  )
else
  avm_oracle_dep = disabler()
  message('AVM oracle tests disabled: no ' + avm_lib)
endif

foreach module : [
  'Bitstream',
  'Common',
  'Dsp',
  'Entropy',
  'Transform',
  'Quant',
  'Intra',
  'Filter',
  'App',
]
  subdir(module)
endforeach
