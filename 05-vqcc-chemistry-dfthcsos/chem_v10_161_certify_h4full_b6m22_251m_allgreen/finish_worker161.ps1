# SPDX-License-Identifier: Apache-2.0
# Only retire a redundant alternate seed from this run after checking its exact PID, command and start.
param([int]$WorkerId,[string]$Arguments,[string]$Started)
$ErrorActionPreference='Stop'
$pass=Get-CimInstance Win32_Process -Filter "ProcessId=$WorkerId"
if(!$pass){return}
if($pass.Name -ne 'python.exe' -or !$pass.CommandLine.EndsWith(" -I -B -u run161.py $Arguments") -or $pass.CreationDate.ToString('yyyy-MM-dd HH:mm:ss') -ne $Started){throw "Identity mismatch"}
if (!('Check161' -as [type])){
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class Check161 {
 [DllImport("kernel32.dll")] public static extern bool GetProcessWorkingSetSizeEx(IntPtr handle,out UIntPtr min,out UIntPtr max,out uint flags);
}
"@
}
$proc=Get-Process -Id $WorkerId
$lo=[UIntPtr]::Zero
$hi=[UIntPtr]::Zero
$flags=[uint32]0
if(![Check161]::GetProcessWorkingSetSizeEx($proc.Handle,[ref]$lo,[ref]$hi,[ref]$flags)){throw "cannot read limit"}
if($hi.ToUInt64() -gt 220000000 -or !($flags -band 4) -or $proc.PeakWorkingSet64 -gt 240000000){throw "limit"}
$rec=[ordered]@{pid=$WorkerId;argv=$Arguments;ts_utc=[DateTime]::UtcNow.ToString('o');ws_cap_bytes=$hi.ToUInt64();flags=$flags;peak_rss_bytes=$proc.PeakWorkingSet64;retired='Redundant alternate search after verified results. OS peak read immediately before stop.'}
Stop-Process -InputObject $proc
$proc.WaitForExit()
$rec | ConvertTo-Json -Compress | Add-Content -LiteralPath logs\peak.jsonl
$rec
