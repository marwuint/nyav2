test(
  'inverse_1d_oracle',
  executable(
    'inverse_1d_oracle',
    files('inverse_1d_oracle.cpp'),
    dependencies: avm_oracle_dep,
    link_args: [
      '-Wl,--unresolved-symbols=ignore-in-object-files',
      '-Wl,--no-fatal-warnings',
    ],
  ),
)
