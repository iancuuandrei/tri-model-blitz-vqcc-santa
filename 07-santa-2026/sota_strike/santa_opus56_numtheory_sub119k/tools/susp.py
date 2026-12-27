"""susp.py <pid> <suspend|resume> : pause / continue one of my own engine processes (checks the image path first)"""
import sys, ctypes, ctypes.wintypes as w
pid=int(sys.argv[1]); k=ctypes.windll.kernel32; nt=ctypes.windll.ntdll
k.OpenProcess.restype=w.HANDLE; h=k.OpenProcess(0x0800|0x1000,False,pid)
if not h: sys.exit('cannot open')
b=ctypes.create_unicode_buffer(1024); n=w.DWORD(1024); k.QueryFullProcessImageNameW(w.HANDLE(h),0,b,ctypes.byref(n))
if 'santa_opus56_numtheory_sub119k' not in b.value: sys.exit('not my process: '+b.value)
f=nt.NtSuspendProcess if sys.argv[2]=='suspend' else nt.NtResumeProcess
print(sys.argv[2],pid,b.value,hex(f(w.HANDLE(h))&0xffffffff)); k.CloseHandle(w.HANDLE(h))
