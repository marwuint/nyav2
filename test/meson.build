fs = import('fs')
test_inc = include_directories('.')

test(
  'bit_writer',
  executable(
    'bit_writer_test',
    files('bit_writer_test.cpp'),
    dependencies: nyav2_dep,
    include_directories: test_inc,
  ),
)

avm_dir = get_option('avm_dir')
if avm_dir == ''
  avm_dir = fs.parent(meson.project_source_root()) / 'av2-ref/avm'
endif
if fs.exists(avm_dir / 'build/config/avm_config.h')
  subdir('oracle')
else
  message('AVM oracle tests disabled: no built AVM at ' + avm_dir)
endif
