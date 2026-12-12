project(
  'nyav2',
  'cpp',
  'c',
  version: '0.0.0',
  license: 'BSD-3-Clause-Clear',
  meson_version: '>=1.3',
  default_options: [
    'cpp_std=c++26',
    'c_std=c17',
    'buildtype=release',
    'warning_level=3',
    'werror=true',
    'cpp_eh=none',
    'cpp_rtti=false',
    'b_ndebug=if-release',
  ],
)

cxx = meson.get_compiler('cpp')
if cxx.get_id() != 'gcc' or cxx.version().version_compare('<16')
  error('nyav2 requires GCC >= 16 (developed on GCC 17); found ' + cxx.get_id() + ' ' + cxx.version())
endif

cpp_flags = [
  '-Wconversion',
  '-Wsign-conversion',
  '-Wshadow',
  '-Wold-style-cast',
  '-Wnull-dereference',
  '-Wdouble-promotion',
  '-Wimplicit-fallthrough',
  '-Wcast-qual',
  '-Wundef',
  '-U_FORTIFY_SOURCE',
]
if get_option('hardening')
  cpp_flags += ['-fhardened', '-Wno-hardened', '-D_GLIBCXX_ASSERTIONS']
endif
if get_option('contracts') != 'off'
  cpp_flags += [
    '-fcontracts',
    '-fcontract-evaluation-semantic=' + get_option('contracts'),
    '-DNYAV2_HAS_CONTRACTS=1',
  ]
  add_project_link_arguments('-fcontracts', language: 'cpp')
endif
if get_option('b_sanitize') != 'none'
  cpp_flags += ['-Wno-error=maybe-uninitialized', '-Wno-error=stringop-overflow']
endif
if get_option('b_coverage')
  cpp_flags += ['-fprofile-update=atomic']
endif
if get_option('b_pgo') == 'generate'
  cpp_flags += ['-fprofile-update=prefer-atomic']
elif get_option('b_pgo') == 'use'
  cpp_flags += ['-Wno-missing-profile']
endif
add_project_arguments(cxx.get_supported_arguments(cpp_flags), language: 'cpp')

subdir('Source/Lib')
subdir('Source/App')
subdir('tools')
subdir('test')

python = find_program('python3')
lint = files('tools/lint.py')
run_target('format', command: [python, lint, 'format'])
run_target('lint-format', command: [python, lint, 'check-format'])
run_target('lint-tidy', command: [python, lint, 'tidy'])
run_target('lint-jumbo', command: [python, lint, 'jumbo'])
run_target('lint-analyze', command: [python, lint, 'analyze'])
run_target('clones', command: [python, lint, 'clones'])
run_target('lint', command: [python, lint, 'all'])

foreach tool : ['bench', 'cores', 'builds', 'quick_test']
  test(
    tool + '_selftest',
    python,
    args: [files('tools' / tool + '.py'), 'selftest'],
    env: {'PYTHONDONTWRITEBYTECODE': '1'},
    suite: 'Tools',
    timeout: 60,
  )
endforeach
