# Loads MSVC x64 build environment into the current PowerShell session (cached in build\.vsenv-cache.json).
if ($env:STIMS_VSENV -eq '1') { return }
$candidates = @(
  (Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat'),
  (Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'),
  (Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat')
)
$vcvars = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $vcvars) { throw "vcvars64.bat not found" }

$vcTicks = (Get-Item -LiteralPath $vcvars).LastWriteTimeUtc.Ticks
$repoRoot = Split-Path -Parent $PSScriptRoot
$cacheDir = Join-Path $repoRoot 'build'
$cachePath = Join-Path $cacheDir '.vsenv-cache.json'

if (Test-Path -LiteralPath $cachePath) {
  try {
    $c = Get-Content -LiteralPath $cachePath -Raw | ConvertFrom-Json -AsHashtable
    if ($c.vcTicks -eq $vcTicks -and $c.vars -and $c.vars.ContainsKey('INCLUDE')) {
      foreach ($k in $c.vars.Keys) {
        [Environment]::SetEnvironmentVariable($k, [string]$c.vars[$k], 'Process')
      }
      $env:STIMS_VSENV = '1'
      return
    }
  } catch { }
}

$before = @{}
foreach ($e in [Environment]::GetEnvironmentVariables('Process').GetEnumerator()) {
  $before[$e.Key.ToUpperInvariant()] = [string]$e.Value
}
$lines = cmd /c "`"$vcvars`" >nul && set"
$diff = @{}
foreach ($l in $lines) {
  $i = $l.IndexOf('=')
  if ($i -gt 0) {
    $k = $l.Substring(0, $i)
    $v = $l.Substring($i + 1)
    [Environment]::SetEnvironmentVariable($k, $v, 'Process')
    $ku = $k.ToUpperInvariant()
    if (-not $before.ContainsKey($ku) -or $before[$ku] -ne $v) {
      $diff[$k] = $v
    }
  }
}
try {
  New-Item -ItemType Directory -Force $cacheDir | Out-Null
  @{ vcTicks = $vcTicks; vars = $diff } | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $cachePath -Encoding UTF8
} catch { }
$env:STIMS_VSENV = '1'
