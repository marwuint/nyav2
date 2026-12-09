test(
  'distortion_oracle',
  executable(
    'distortion_oracle',
    files('distortion_oracle.cpp'),
    dependencies: avm_oracle_dep,
    link_args: [
      '-Wl,--unresolved-symbols=ignore-in-object-files',
      '-Wl,--no-fatal-warnings',
      '-Wl,--no-warnings',
    ],
  ),
)
