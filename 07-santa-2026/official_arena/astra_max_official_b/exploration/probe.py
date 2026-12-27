import csv,json,subprocess
from stats import root
def test(s,t,op):
 with open("rules.csv","w",newline="") as f:csv.writer(f).writerows([["id","starting_values","targets","value_limit","registers"],["probe",json.dumps(s),json.dumps(t),1000,48]])
 with open("example.csv","w",newline="") as f:csv.writer(f).writerows([["id","program"],["probe",json.dumps(op)]])
 o=subprocess.run([root.parent.parent/'target'/'release'/'elf-calc.exe',"verify","--input","rules.csv","--submission","example.csv"],capture_output=True,text=True)
 print(s,t,op,o.returncode,o.stdout[:400],o.stderr[:400])
test([2,5],[2,4],[["/",1,0,2],["+",2,2,2]])
test([2,5],[3],[["-",0,1,2],["-",0,2,2],["-",2,0,2]])
test([2,5],[3],[["-",0,0,2],["-",1,0,2]])
test([2,5],[1],[["%",1,0,2]])
test([2,5],[32],[["^",0,1,2]])
test([2,5],[3],[["-",1,0,0]])
