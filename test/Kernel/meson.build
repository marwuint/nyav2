module_tests = [
  'kernel_table_test',
]

if host_machine.cpu_family() == 'x86_64'
  test(
    'simd_symbols_avx2',
    find_program('python3'),
    args: [files('simd_symbols.py'), 'avx2', nyav2_avx2],
    env: {'PYTHONDONTWRITEBYTECODE': '1'},
    suite: 'Kernel',
  )
  test(
    'simd_symbols_avx512',
    find_program('python3'),
    args: [files('simd_symbols.py'), 'avx512', nyav2_avx512],
    env: {'PYTHONDONTWRITEBYTECODE': '1'},
    suite: 'Kernel',
  )
endif
