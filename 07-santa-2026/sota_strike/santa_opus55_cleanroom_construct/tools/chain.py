"""Wait until a campaign's driver process has exited, then start the next campaign (keeps workers busy)."""
import subprocess, sys, time, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
prev, name, workers, plan, seed0 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
def running():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
                         capture_output=True, text=True).stdout
    return any(("campaign.py" in l and f"--name {prev} " in l) for l in out.splitlines())
while running():
    time.sleep(20)
stop = os.path.join(ROOT, "runs", "STOP_" + name)
if os.path.exists(stop):
    os.remove(stop)
subprocess.Popen([sys.executable, "-I", os.path.join(ROOT, "tools", "campaign.py"), "--name", name, "--workers", workers,
                  "--plan", plan, "--hours", "8", "--seed0", seed0],
                 stdout=open(os.path.join(ROOT, "logs", f"campaign_{name}.stdout"), "a"), stderr=subprocess.STDOUT)
print("started", name)
