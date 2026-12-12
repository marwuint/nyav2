fs = import('fs')

app_test_dep = declare_dependency(
  include_directories: include_directories('.'),
  dependencies: nyav2app_dep,
)

test_headers = app_test_dep.partial_dependency(includes: true)
test_dep = declare_dependency(dependencies: [test_headers, nyav2_dep])
header_tests = ['block_geometry_test', 'object_pool_test', 'sample_test']

avm_dir = get_option('avm_dir')
if avm_dir == ''
  avm_dir = fs.parent(meson.project_source_root()) / 'av2-ref/avm'
endif
avm_lib = avm_dir / 'build/libavm.a'
if fs.exists(avm_lib)
  avm_oracle_dep = declare_dependency(
    include_directories: include_directories(
      avm_dir,
      avm_dir / 'build',
      is_system: true,
    ),
    compile_args: ['-DNY_AVM_DIR="' + avm_dir + '"'],
    link_args: [
      avm_lib,
      '-lm',
      '-lpthread',
      '-Wl,--unresolved-symbols=ignore-in-object-files',
      '-Wl,--no-warnings',
    ],
    dependencies: test_dep,
  )
else
  avm_oracle_dep = disabler()
  message('AVM oracle tests disabled: no ' + avm_lib)
endif

test_sources = get_option('test_sources')
if test_sources == ''
  test_sources = meson.project_source_root() / 'test/Sources'
endif

add_test_setup(
  'sanitize',
  timeout_multiplier: 10,
  env: {'LSAN_OPTIONS': 'suppressions=' + meson.current_source_dir() / 'lsan.supp'},
)

slow_tests = {
  'encode_file_test': 90,
  'encoder_determinism_test': 240,
  'frame_header_oracle': 120,
  'inter_decision_test': 90,
  'mode_decision_test': 180,
}

foreach module : [
  'Bitstream',
  'Common',
  'Dsp',
  'Entropy',
  'Transform',
  'Quant',
  'Intra',
  'Filter',
  'Inter',
  'Nn',
  'Runtime',
  'Kernel',
  'Codec',
  'Pipeline',
  'App',
]
  subdir(module)
  foreach name : module_tests
    dep = test_dep
    if name.endswith('_oracle')
      dep = avm_oracle_dep
    elif module == 'App'
      dep = app_test_dep
    elif name in header_tests
      dep = test_headers
    endif
    test(
      name,
      executable(
        name,
        files(module / name + '.cpp'),
        dependencies: dep,
      ),
      args: module == 'App' ? [meson.current_build_dir()] : [],
      suite: slow_tests.has_key(name) ? [module, 'Slow'] : [module],
      timeout: slow_tests.get(name, 30),
    )
  endforeach
endforeach
