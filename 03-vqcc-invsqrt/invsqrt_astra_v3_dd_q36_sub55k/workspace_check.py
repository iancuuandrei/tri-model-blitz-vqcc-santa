from pathlib import Path
assert Path(__file__).parent.resolve()==Path.cwd()
print(Path.cwd())
