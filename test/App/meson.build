module_tests = [
  'encode_file_test',
  'ivf_writer_test',
  'y4m_reader_test',
]

conformance = files('../../tools/conformance.py')
test(
  'conformance_logic',
  find_program('python3'),
  args: ['-I', conformance, '--logic'],
  suite: 'App',
)
test(
  'conformance_selftest',
  find_program('python3'),
  args: ['-I', conformance, '--selftest', '--avm-dir', avm_dir, '--sources', test_sources],
  suite: ['App', 'Slow'],
  timeout: 180,
)

dav2d = get_option('dav2d')
if dav2d == ''
  dav2d = fs.parent(avm_dir) / 'dav2d/build/tools/dav2d'
endif
test(
  'encoder_conformance',
  find_program('python3'),
  args: [
    '-I',
    files('encoder_conformance.py'),
    '--encoder', nyav2enc_exe,
    '--avm-dir', avm_dir,
    '--dav2d', dav2d,
    '--sources', test_sources,
  ],
  suite: ['App', 'Slow'],
  timeout: 900,
)

test(
  'screen_conformance',
  find_program('python3'),
  args: ['-I', files('screen_conformance.py'), nyav2enc_exe, avm_dir, dav2d],
  suite: 'App',
  timeout: 180,
)
