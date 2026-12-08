# Builds STiMS headless Vulkan 1.4 RTX 4090 ray-tracing benchmark testbed (build\stims_bench.exe)
# Usage: pwsh -NoProfile -ExecutionPolicy Bypass -File build.ps1 [-Clean] [-ShadersOnly] [-Test]
param([switch]$Clean, [switch]$ShadersOnly, [switch]$Test)
$ErrorActionPreference = 'Stop'
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$root = $PSScriptRoot
. (Join-Path $root 'tools\vsenv.ps1')

$out = Join-Path $root 'build\out'
$obj = Join-Path $root 'build\obj'
$spvDir = Join-Path $root 'build\spv'
if ($Clean) {
  foreach ($d in $out, $obj, $spvDir) {
    if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force }
  }
}
foreach ($d in $out, $obj, $spvDir) { New-Item -ItemType Directory -Force $d | Out-Null }

# Locate Vulkan 1.4 headers & SPIR-V-enabled DXC:
#   1) local build\tools\ (optional staged tools)
#   2) standard LunarG Vulkan SDK ($env:VULKAN_SDK)
#   3) dxc.exe on PATH
$localTools = Join-Path $root 'build\tools'
$vkCandidates = @(
  (Join-Path $localTools 'vulkan-headers\include'),
  $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK 'Include' })
) | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'vulkan\vulkan.h')) }
$vkInc = $vkCandidates | Select-Object -First 1
if (-not $vkInc) { throw "Vulkan headers not found. Install the LunarG Vulkan SDK (set VULKAN_SDK) or stage headers at build\tools\vulkan-headers\include." }

$dxcCandidates = @(
  (Join-Path $localTools 'dxc\dxc.exe'),
  $(if ($env:VULKAN_SDK) { Join-Path $env:VULKAN_SDK 'Bin\dxc.exe' }),
  $(if (Get-Command dxc.exe -ErrorAction SilentlyContinue) { (Get-Command dxc.exe).Source })
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
$dxc = $dxcCandidates | Select-Object -First 1
if (-not $dxc) { throw "SPIR-V dxc.exe not found. Install the LunarG Vulkan SDK (set VULKAN_SDK), add dxc.exe to PATH, or stage it at build\tools\dxc\dxc.exe." }

function Get-MaxTicks([string[]]$paths) {
  $m = (Get-Item -LiteralPath $PSCommandPath).LastWriteTimeUtc.Ticks
  foreach ($p in $paths) {
    if (Test-Path -LiteralPath $p) {
      $t = (Get-Item -LiteralPath $p).LastWriteTimeUtc.Ticks
      if ($t -gt $m) { $m = $t }
    }
  }
  return $m
}

# Compile HLSL compute shaders -> SPIR-V (.spv)
$shaderDir = Join-Path $root 'src\shaders'
$sharedHeaders = @(
  (Join-Path $shaderDir 'common.hlsli'),
  (Join-Path $shaderDir 'manifold.hlsli')
)
$shaderSpecs = @(
  @{ src = 'gbuf.hlsl';        entry = 'cs_main';          out = 'gbuf.spv' },
  @{ src = 'ref_pt.hlsl';      entry = 'cs_pt';            out = 'ref_pt.spv' },
  @{ src = 'ref_pt.hlsl';      entry = 'cs_restir_pt_gen'; out = 'restir_pt_gen.spv' },
  @{ src = 'ref_pt.hlsl';      entry = 'cs_restir_pt_reuse'; out = 'restir_pt_reuse.spv' },
  @{ src = 'fwd_lt.hlsl';      entry = 'cs_seed_lt';       out = 'fwd_lt.spv' },
  @{ src = 'fwd_lt.hlsl';      entry = 'cs_resolve_lt';    out = 'resolve_lt.spv' },
  @{ src = 'sppm.hlsl';        entry = 'cs_sppm_clear';    out = 'sppm_clear.spv' },
  @{ src = 'sppm.hlsl';        entry = 'cs_sppm_splat';    out = 'sppm_splat.spv' },
  @{ src = 'sppm.hlsl';        entry = 'cs_sppm_gather';   out = 'sppm_gather.spv' },
  @{ src = 'sms.hlsl';         entry = 'cs_sms';           out = 'sms.spv' },
  @{ src = 'sms.hlsl';         entry = 'cs_ssp_sms';       out = 'ssp_sms.spv' },
  @{ src = 'sms.hlsl';         entry = 'cs_ssp_reuse';     out = 'ssp_reuse.spv' },
  @{ src = 'restir_bdpt.hlsl'; entry = 'cs_bdpt_temp';     out = 'bdpt_temp.spv' },
  @{ src = 'restir_bdpt.hlsl'; entry = 'cs_bdpt_spat';     out = 'bdpt_spat.spv' },
  @{ src = 'stims.hlsl';       entry = 'cs_stims_temp';    out = 'stims_temp.spv' },
  @{ src = 'stims.hlsl';       entry = 'cs_stims_spat';    out = 'stims_spat.spv' },
  @{ src = 'stims.hlsl';       entry = 'cs_stims_shade';   out = 'stims_shade.spv' },
  @{ src = 'mv_bench.hlsl';    entry = 'cs_mv_bench';      out = 'mv_bench.spv' }
)

$compiled = 0
foreach ($s in $shaderSpecs) {
  $srcPath = Join-Path $shaderDir $s.src
  if (-not (Test-Path -LiteralPath $srcPath)) { continue }
  $spvPath = Join-Path $spvDir $s.out
  $deps = @($srcPath) + $sharedHeaders
  $need = $Clean -or -not (Test-Path -LiteralPath $spvPath) -or ((Get-Item -LiteralPath $spvPath).LastWriteTimeUtc.Ticks -lt (Get-MaxTicks $deps))
  if (-not $need) { continue }
  $dxcArgs = @(
    '-spirv', '-fspv-target-env=vulkan1.3', '-T', 'cs_6_6', '-E', $s.entry,
    '-O3', '-I', $shaderDir, '-Fo', $spvPath, $srcPath
  )
  $log = & $dxc @dxcArgs 2>&1
  if ($LASTEXITCODE -ne 0) {
    Write-Host "DXC FAILED on $($s.src) [$($s.entry)]:" -ForegroundColor Red
    $log | ForEach-Object { Write-Host $_ }
    throw "Shader compile failed"
  }
  $compiled++
}
Write-Host "Shaders ready ($compiled compiled) in $([math]::Round($sw.Elapsed.TotalSeconds,2))s" -ForegroundColor Green
if ($ShadersOnly) { return }

# Compile C++20 host
$cppFiles = @(
  (Join-Path $root 'src\core\vk_ctx.cpp'),
  (Join-Path $root 'src\core\io_utils.cpp'),
  (Join-Path $root 'src\scenes\scenes.cpp'),
  (Join-Path $root 'src\core\main.cpp')
)
$existingCpp = $cppFiles | Where-Object { Test-Path -LiteralPath $_ }
if ($existingCpp.Count -eq 0) {
  Write-Host "No C++ sources yet; skipping link." -ForegroundColor Yellow
  return
}
$hdrs = Get-ChildItem -Path (Join-Path $root 'src') -Include *.h -Recurse | ForEach-Object { $_.FullName }
$cxx = @('/nologo', '/std:c++20', '/EHsc', '/O2', '/Z7', '/W3', '/MT', '/DNOMINMAX', '/D_CRT_SECURE_NO_WARNINGS',
  "/I$vkInc", "/I$(Join-Path $root 'src')")

$objs = @()
foreach ($f in $existingCpp) {
  $name = [System.IO.Path]::GetFileNameWithoutExtension($f)
  $o = Join-Path $obj "$name.obj"
  $objs += $o
  $need = $Clean -or -not (Test-Path -LiteralPath $o) -or ((Get-Item -LiteralPath $o).LastWriteTimeUtc.Ticks -lt (Get-MaxTicks (@($f) + $hdrs)))
  if (-not $need) { continue }
  $clArgs = $cxx + @('/c', $f, "/Fo$o")
  $log = & cl @clArgs 2>&1
  if ($LASTEXITCODE -ne 0) {
    $log | ForEach-Object { Write-Host $_ }
    throw "Compile failed: $f"
  }
}

$exe = Join-Path $out 'stims_bench.exe'
$linkArgs = @('/nologo', '/DEBUG', "/OUT:$exe") + $objs + @('kernel32.lib', 'user32.lib')
$linkLog = & link @linkArgs 2>&1
if ($LASTEXITCODE -ne 0) {
  $linkLog | ForEach-Object { Write-Host $_ }
  throw "Link failed"
}
Write-Host "Built $exe in $([math]::Round($sw.Elapsed.TotalSeconds,2))s" -ForegroundColor Green

if ($Test) {
  Write-Host "Running FP64 oracle..." -ForegroundColor Cyan
  & python (Join-Path $root 'tests\oracle\stims_fp64_oracle.py')
  if ($LASTEXITCODE -ne 0) { throw "FP64 oracle failed" }
  Write-Host "Running GPU silicon smoke test..." -ForegroundColor Cyan
  & $exe --selftest --validate
  if ($LASTEXITCODE -ne 0) { throw "GPU selftest failed" }
}
