test(
  'range_encoder',
  executable(
    'range_encoder_test',
    files('range_encoder_test.cpp'),
    dependencies: test_dep,
  ),
)

test(
  'range_encoder_oracle',
  executable(
    'range_encoder_oracle',
    files('range_encoder_oracle.cpp'),
    dependencies: avm_oracle_dep,
  ),
)

test(
  'cdf_oracle',
  executable(
    'cdf_oracle',
    files('cdf_oracle.cpp'),
    dependencies: avm_oracle_dep,
  ),
)

test(
  'scan_oracle',
  executable(
    'scan_oracle',
    files('scan_oracle.cpp'),
    dependencies: avm_oracle_dep,
  ),
)

test(
  'default_cdfs_oracle',
  executable(
    'default_cdfs_oracle',
    files('default_cdfs_oracle.cpp'),
    cpp_args: '-DNY_AVM_DIR="' + avm_dir + '"',
    dependencies: avm_oracle_dep,
  ),
)
