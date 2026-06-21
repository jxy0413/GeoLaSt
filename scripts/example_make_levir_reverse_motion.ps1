param(
    [string]$DataRoot = "DATA/LEVIR-CD/test",
    [string]$OutDir = "outputs/LEVIR-CD/reverse_t2_motion"
)

python tools/make_diagnostic_pairs.py `
  --image-a-dir "$DataRoot/A" `
  --image-b-dir "$DataRoot/B" `
  --label-dir "$DataRoot/label" `
  --output-dir "$OutDir" `
  --mode no_change `
  --target T2 `
  --degradation motion_blur `
  --strength len9_angle45
