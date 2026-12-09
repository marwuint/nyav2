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
  suite: 'App',
  timeout: 180,
)
