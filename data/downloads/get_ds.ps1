# Download the DS dataset (Zenodo 10.5281/zenodo.24358401, CC BY 4.0) in 6 parts and verify MD5s.
$ErrorActionPreference = 'Stop'
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$parts = [ordered]@{
  'DS.zip.001' = '1cdca135d97592d495b6a79c84c4bc38'
  'DS.zip.002' = '719f2d4e8e1a500ec5c34d016eef62a9'
  'DS.zip.003' = '5f5189714cf577e0563d444dbce0f93d'
  'DS.zip.004' = 'a622fe02156e807026785054ba2256b8'
  'DS.zip.005' = '9db159539450e8efa6923a4eb525b51c'
  'DS.zip.006' = '9eaab45642cc0655ad5416491b1fd0d5'
}
$ProgressPreference = 'SilentlyContinue'
foreach ($name in $parts.Keys) {
  $f = Join-Path $dir $name
  for ($try = 1; $try -le 3; $try++) {
    if (-not (Test-Path $f) -or (Get-FileHash $f -Algorithm MD5).Hash.ToLower() -ne $parts[$name]) {
      Write-Output "downloading $name (try $try) $(Get-Date -Format T)"
      Invoke-WebRequest "https://zenodo.org/api/records/24358401/files/$name/content" -OutFile $f -UseBasicParsing
    }
    if ((Get-FileHash $f -Algorithm MD5).Hash.ToLower() -eq $parts[$name]) { Write-Output "ok $name"; break }
  }
  if ((Get-FileHash $f -Algorithm MD5).Hash.ToLower() -ne $parts[$name]) { throw "checksum mismatch: $name" }
}
# join the parts into one zip
$out = Join-Path $dir 'DS.zip'
$fs = [IO.File]::Create($out)
foreach ($name in $parts.Keys) { $b = [IO.File]::OpenRead((Join-Path $dir $name)); $b.CopyTo($fs); $b.Close() }
$fs.Close()
Write-Output "joined DS.zip $((Get-Item $out).Length) bytes"
