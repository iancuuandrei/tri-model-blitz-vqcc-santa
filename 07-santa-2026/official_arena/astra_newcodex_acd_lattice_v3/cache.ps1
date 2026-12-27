. .\env.ps1
$cache = 'D:\Caches\Rust\cargo\registry'
$idx = 'index.crates.io-1949cf8c6b5b557f'
$dst = "$env:CARGO_HOME\registry"
New-Item -Path "$dst\cache\$idx","$dst\index\$idx\.cache" -Force -ItemType Directory | Out-Null
Copy-Item -LiteralPath "$cache\index\$idx\config.json" -Destination "$dst\index\$idx\config.json"
$deps = @('num-bigint','num-integer','num-traits','autocfg','zmij','ryu','serde_core') + @(Get-Content ..\..\Cargo.lock | Where-Object {$_ -match '^name = '} | ForEach-Object {$_.Split('"')[1]})
foreach ($name in $deps | Sort-Object -Unique) {
  $sub = if ($name.Length -lt 3) { "$($name.Length)" } elseif ($name.Length -eq 3) {"3\$($name[0])"} else {"$($name.Substring(0,2))\$($name.Substring(2,2))"}
  $path = "$cache\index\$idx\.cache\$sub\$name"
  if (Test-Path -LiteralPath $path) {
    New-Item -Path "$dst\index\$idx\.cache\$sub" -ItemType Directory -Force | Out-Null
    Copy-Item -LiteralPath $path -Destination "$dst\index\$idx\.cache\$sub\$name"
    Copy-Item -Path "$cache\cache\$idx\$name-[0-9]*.crate" -Destination "$dst\cache\$idx"
  }
}

