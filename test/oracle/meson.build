avm_inc = include_directories(
  avm_dir,
  avm_dir / 'build',
  is_system: true,
)
avm_bitwriter = static_library(
  'avm_bitwriter',
  files(
    avm_dir / 'avm_dsp/bitwriter_buffer.c',
    avm_dir / 'avm/src/avm_integer.c',
  ),
  include_directories: avm_inc,
  c_args: ['-w'],
)

test(
  'oracle_bit_writer',
  executable(
    'avm_bit_writer_oracle',
    files('avm_bit_writer_oracle.cpp'),
    dependencies: nyav2_dep,
    include_directories: [test_inc, avm_inc],
    link_with: avm_bitwriter,
  ),
)
