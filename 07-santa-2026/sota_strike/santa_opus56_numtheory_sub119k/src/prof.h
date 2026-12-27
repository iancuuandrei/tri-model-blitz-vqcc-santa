// tiny in-process sampling profiler (Windows): samples RIP of one worker thread of this very process, writes raw addresses
#pragma once
#ifdef PROF
#include <windows.h>
#include <thread>
#include <atomic>
#include <unordered_map>
#include <cstdio>
struct Profiler { std::unordered_map<unsigned long long, unsigned> h; std::atomic<bool> stop{false}; std::thread t; HANDLE th = nullptr;
    void start() { DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &th, 0, FALSE, DUPLICATE_SAME_ACCESS); t = std::thread([this] { timeBeginPeriod_(); while (!stop) { Sleep(1); SuspendThread(th); CONTEXT c; c.ContextFlags = CONTEXT_CONTROL; if (GetThreadContext(th, &c)) h[c.Rip]++; ResumeThread(th); } }); }
    static void timeBeginPeriod_() { HMODULE m = LoadLibraryA("winmm.dll"); if (m) { auto f = (UINT(WINAPI*)(UINT))GetProcAddress(m, "timeBeginPeriod"); if (f) f(1); } }
    void finish(const char* fn) { stop = true; t.join(); FILE* f = fopen(fn, "w"); unsigned long long base = (unsigned long long)GetModuleHandleA(nullptr); fprintf(f, "base %llx\n", base); for (auto& p : h) fprintf(f, "%llx %u\n", p.first, p.second); fclose(f); } };
#endif
