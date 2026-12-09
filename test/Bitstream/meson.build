test(
  'bit_writer',
  executable(
    'bit_writer_test',
    files('bit_writer_test.cpp'),
    dependencies: test_dep,
  ),
)

test(
  'bit_writer_oracle',
  executable(
    'bit_writer_oracle',
    files('bit_writer_oracle.cpp'),
    dependencies: avm_oracle_dep,
  ),
)

test(
  'obu',
  executable(
    'obu_test',
    files('obu_test.cpp'),
    dependencies: test_dep,
  ),
)

test(
  'obu_oracle',
  executable(
    'obu_oracle',
    files('obu_oracle.cpp'),
    dependencies: avm_oracle_dep,
    link_args: [
      '-Wl,--unresolved-symbols=ignore-in-object-files',
      '-Wl,--no-fatal-warnings',
    ],
  ),
)
