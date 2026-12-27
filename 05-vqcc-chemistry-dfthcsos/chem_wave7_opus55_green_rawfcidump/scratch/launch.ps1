param([string]$Cwd, [string]$Log, [string]$Cmd)
# Spawn through WMI so the job is not a descendant of the calling shell (survives session interrupts).
$full = "cmd.exe /c $Cmd > `"$Log`" 2>&1"
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=$full; CurrentDirectory=$Cwd}
"pid=$($r.ProcessId) rc=$($r.ReturnValue)"
