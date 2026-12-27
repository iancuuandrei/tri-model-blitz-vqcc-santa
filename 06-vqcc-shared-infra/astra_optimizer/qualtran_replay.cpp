// Optional external cross-check, links to unmodified Qualtran kickmix C++.
// Usage: qualtran_replay stem input_and_expected_u64_pairs repeats
#include "kickmix/simd/simd.h"
#include "kickmix/sim/sim.h"
#include <fstream>
#include <chrono>
#include <stdexcept>
using namespace kickmix;

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    std::string stem = argv[1];
    FILE *binary = fopen((stem + ".kmb").c_str(), "rb");
    FILE *text = fopen((stem + ".kmx").c_str(), "rb");
    if (!binary || !text) throw std::runtime_error("missing files");
    Circuit c = Circuit::from_kmb_file(binary);
    Circuit kmx = Circuit::from_kmx_file(text);
    fclose(text);
    fclose(binary);
    if (!(kmx == c)) throw std::runtime_error("KMX/KMB mismatch");
    if (c.register_data.size()!=1 || c.register_data[0].name!="x")
        throw std::runtime_error("bad register");
    auto reg = c.register_data[0].contents;
    for (size_t j=0; j<reg.size(); ++j)
        if (!reg[j].is_qubit() || reg[j].untagged_id()!=j)
            throw std::runtime_error("bad endian");
    std::ifstream in(argv[2], std::ios::binary);
    if (!in) throw std::runtime_error("no inputs");
    Sim<b512,false> sim(std::mt19937_64{20261225});
    sim.configure_for(c);
    int repeats = std::stoi(argv[3]);
    uint64_t pairs[512][2], seen=0;
    auto start = std::chrono::steady_clock::now();
    while (true) {
        in.read(reinterpret_cast<char*>(pairs), sizeof(pairs));
        if (in.gcount()%16) throw std::runtime_error("short record");
        size_t n=in.gcount()/16;
        if (!n) break;
        std::vector<b512> expected(c.num_qubits);
        for (size_t i=0; i<n; ++i)
            for (size_t j=0; j<reg.size(); ++j)
                expected[j].set_bit(i, (pairs[i][0]>>j)&1);
        for (int r=0; r<repeats; ++r) {
            sim.clear_for_shot();
            auto q=sim.qubit_span();
            std::copy(expected.begin(), expected.end(), q.begin());
            sim.apply(c);
            if (memcmp(q.data(),expected.data(),sizeof(b512)*c.num_qubits))
                throw std::runtime_error("input or scratch mismatch");
            for (size_t i=0; i<n; ++i) {
                auto angle = sim.read_shot_phase(i);
                if (angle.words[0]!=0 || angle.words[1]!=pairs[i][1])
                    throw std::runtime_error("phase mismatch on x="+std::to_string(pairs[i][0]));
            }
        }
        seen+=n;
    }
    if (!seen || !in.eof() || repeats<1) throw std::runtime_error("incomplete test");
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout << stem << " PASS inputs=" << seen << " repeats=" << repeats
              << " Q=" << c.num_qubits << " Toffoli=" << c.num_qqq_ops
              << " ops=" << c.num_ops << " seconds=" << sec << std::endl;
}
