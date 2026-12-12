module_tests = []
meson_levels = []
foreach arch, levels : simd_levels
  foreach level, args : levels
    meson_levels += arch + ':' + level
  endforeach
endforeach
test(
  'kernel_table_test',
  executable(
    'kernel_table_test',
    files('kernel_table_test.cpp'),
    dependencies: test_dep,
    cpp_args: [
      '-DNYAV2_MESON_LEVELS="' + ' '.join(meson_levels) + '"',
      '-DNYAV2_MESON_SIMD_ARCH="' + simd_arch + '"',
    ],
  ),
  suite: ['Kernel', 'Slow'],
  timeout: 120,
)

foreach level, library : nyav2_level_libraries
  test(
    'simd_symbols_' + level,
    find_program('python3'),
    args: [files('simd_symbols.py'), level, library],
    env: {'PYTHONDONTWRITEBYTECODE': '1'},
    suite: 'Kernel',
  )
endforeach
