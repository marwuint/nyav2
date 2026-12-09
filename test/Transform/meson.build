foreach name : [
  'inverse_1d_oracle',
  'secondary_oracle',
  'inverse_2d_oracle',
  'forward_1d_oracle',
  'forward_2d_oracle',
]
  test(
    name,
    executable(name, files(name + '.cpp'), dependencies: avm_oracle_dep),
  )
endforeach
