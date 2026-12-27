#pragma once
#include "arith.hpp"
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <iostream>

struct Inst {
    char op; // '+', '-', '*', '/'
    u8 a, b, d;
};

using Program = std::vector<Inst>;

struct Puzzle {
    std::string id;
    std::vector<u64> starts;
    std::vector<u64> targets;
    u64 limit = 0;
    int regs = 48;
};

static inline std::vector<u64> parse_u64_list(const std::string& s) {
    std::vector<u64> res;
    u64 cur = 0;
    bool in_num = false;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            cur = cur * 10 + (u64)(c - '0');
            in_num = true;
        } else if (in_num) {
            res.push_back(cur);
            cur = 0;
            in_num = false;
        }
    }
    if (in_num) res.push_back(cur);
    return res;
}

static inline std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\r') continue;
        if (in_q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_q = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                in_q = true;
            } else if (c == ',') {
                fields.push_back(std::move(cur));
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

static inline Program parse_program_json(const std::string& s) {
    Program prog;
    size_t i = 0, n = s.size();
    while (i < n) {
        if (s[i] == '"' && i + 2 < n && s[i + 2] == '"') {
            char op = s[i + 1];
            if (op == '+' || op == '-' || op == '*' || op == '/') {
                i += 3;
                int nums[3] = {0, 0, 0};
                int got = 0;
                while (i < n && got < 3) {
                    if (s[i] >= '0' && s[i] <= '9') {
                        int v = 0;
                        while (i < n && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i] - '0'); ++i; }
                        nums[got++] = v;
                    } else {
                        ++i;
                    }
                }
                if (got == 3) {
                    prog.push_back({op, (u8)nums[0], (u8)nums[1], (u8)nums[2]});
                }
                continue;
            }
        }
        ++i;
    }
    return prog;
}

static inline std::vector<Puzzle> load_puzzles_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open puzzles: " + path);
    std::string line;
    std::getline(f, line); // header
    std::vector<Puzzle> out;
    while (std::getline(f, line)) {
        if (line.empty() || line == "\r") continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 5) continue;
        Puzzle p;
        p.id = cols[0];
        p.starts = parse_u64_list(cols[1]);
        p.targets = parse_u64_list(cols[2]);
        p.limit = std::stoull(cols[3]);
        p.regs = std::stoi(cols[4]);
        out.push_back(std::move(p));
    }
    return out;
}

static inline std::unordered_map<std::string, Program> load_submission_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open submission: " + path);
    std::string line;
    std::getline(f, line);
    std::unordered_map<std::string, Program> out;
    while (std::getline(f, line)) {
        if (line.empty() || line == "\r") continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 2) continue;
        out[cols[0]] = parse_program_json(cols[1]);
    }
    return out;
}

static inline std::unordered_map<std::string, std::vector<Program>> load_starts_csv(const std::string& path) {
    std::ifstream f(path);
    std::unordered_map<std::string, std::vector<Program>> out;
    if (!f) return out;
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        if (line.empty() || line == "\r") continue;
        auto cols = parse_csv_row(line);
        if (cols.size() < 3) continue;
        out[cols[0]].push_back(parse_program_json(cols[2]));
    }
    return out;
}

static inline bool verify_program(const Puzzle& p, const Program& prog, std::string* err = nullptr) {
    if (prog.size() > 4096) { if (err) *err = "too many ops"; return false; }
    u64 reg[48] = {};
    for (size_t i = 0; i < p.starts.size(); ++i) reg[i] = p.starts[i];
    std::unordered_set<u64> rem(p.targets.begin(), p.targets.end());
    for (u64 v : p.starts) rem.erase(v);
    for (size_t pc = 0; pc < prog.size(); ++pc) {
        const auto& ins = prog[pc];
        if (ins.a >= 48 || ins.b >= 48 || ins.d >= 48) { if (err) *err = "bad reg"; return false; }
        u64 x = reg[ins.a], y = reg[ins.b];
        if (!x || !y) { if (err) *err = "undef reg"; return false; }
        u128 v = 0;
        switch (ins.op) {
            case '+': v = (u128)x + y; break;
            case '-': if (x <= y) { if (err) *err = "sub <= 0"; return false; } v = x - y; break;
            case '*': v = (u128)x * y; break;
            case '/': if (x % y != 0) { if (err) *err = "inexact div"; return false; } v = x / y; break;
            default: if (err) *err = "bad op"; return false;
        }
        if (v == 0 || v > p.limit) { if (err) *err = "overflow"; return false; }
        reg[ins.d] = (u64)v;
        rem.erase((u64)v);
    }
    if (!rem.empty()) { if (err) *err = "missing target"; return false; }
    return true;
}

static inline std::vector<u64> program_values(const Puzzle& p, const Program& prog) {
    u64 reg[48] = {};
    for (size_t i = 0; i < p.starts.size(); ++i) reg[i] = p.starts[i];
    std::unordered_set<u64> seen(p.starts.begin(), p.starts.end());
    std::vector<u64> out;
    out.reserve(prog.size());
    for (const auto& ins : prog) {
        u64 x = reg[ins.a], y = reg[ins.b];
        u64 v = 0;
        if (ins.op == '+') v = x + y;
        else if (ins.op == '-') v = x - y;
        else if (ins.op == '*') v = x * y;
        else if (ins.op == '/') v = x / y;
        reg[ins.d] = v;
        if (seen.insert(v).second) out.push_back(v);
    }
    return out;
}

static inline void write_submission_csv(const std::string& path, const std::vector<Puzzle>& puzzles,
                                        const std::unordered_map<std::string, Program>& subs) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write submission: " + path);
    f << "id,program\n";
    for (const auto& p : puzzles) {
        const auto& prog = subs.at(p.id);
        f << p.id << ",\"[";
        for (size_t i = 0; i < prog.size(); ++i) {
            if (i) f << ',';
            f << "[\"\"";
            f << prog[i].op;
            f << "\"\"," << (int)prog[i].a << ',' << (int)prog[i].b << ',' << (int)prog[i].d << ']';
        }
        f << "]\"\n";
    }
}
