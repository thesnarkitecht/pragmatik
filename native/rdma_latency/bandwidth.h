// Time one direction at a time. Both endpoints verify the entire payload before reuse.
#pragma once
#include "jaccl/jaccl.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

void print_samples(const std::vector<double>& values);

inline void check_bandwidth(jaccl::Group& group, jaccl::TCPAllGather& control) {
  constexpr int warmups = 2, repeats = 9;
  const int rank = group.rank();
  for (int src = 0; src < group.size(); ++src) {
    for (int dst = 0; dst < group.size(); ++dst) {
      if (src == dst) continue;
      char ready = 1, peers[6];
      control(&ready, peers, 1);
      if (rank != src && rank != dst) continue;
      for (const size_t bytes : {4u, 32768u, 65536u, 1048576u, 8388608u}) {
        const int variants = bytes == 65536 ? 2 : 1;
        std::array<std::vector<double>, 2> timings;
        std::vector<uint32_t> expected(bytes / sizeof(uint32_t)), received(expected.size());
        for (int trial = 0; trial < warmups + repeats; ++trial) {
          for (int order = 0; order < variants; ++order) {
            const int variant = (order + trial) % variants;
            const int parts = variant + 1;
            const size_t part_bytes = bytes / parts;
            const uint32_t tag = ((src * 7 + dst) * 32 + trial) * 2 + variant;
            for (size_t i = 0; i < expected.size(); ++i)
              expected[i] = static_cast<uint32_t>(i * 2654435761u) ^ tag;
            uint32_t marker = tag, reply = 0;
            if (rank == src) {
              group.recv(&reply, sizeof(reply), dst);
              if (reply != tag) throw std::runtime_error("Unexpected readiness tag");
              const auto start = std::chrono::steady_clock::now();
              for (int i = 0; i < parts; ++i)
                group.send(reinterpret_cast<const char*>(expected.data()) + i * part_bytes, part_bytes, dst);
              group.recv(&reply, sizeof(reply), dst);
              auto duration = std::chrono::steady_clock::now() - start;
              if (reply != (tag ^ 0xabcd)) throw std::runtime_error("Unexpected receipt");
              if (trial >= warmups)
                timings[variant].push_back(std::chrono::duration<double, std::micro>(duration).count());
            } else {
              std::fill(received.begin(), received.end(), ~tag);
              group.send(&marker, sizeof(marker), src);
              for (int i = 0; i < parts; ++i)
                group.recv(reinterpret_cast<char*>(received.data()) + i * part_bytes, part_bytes, src);
              marker = received.back() ^ static_cast<uint32_t>((expected.size()-1) * 2654435761u) ^ 0xabcd;
              group.send(&marker, sizeof(marker), src);
              if (received != expected) throw std::runtime_error("Direct transfer corrupted the payload");
            }
          }
        }
        if (rank == src) {
          for (int i = 0; i < variants; ++i) {
            std::cout << "{\"op\":\"confirmed_transfer\",\"src\":" << src << ",\"dst\":" << dst
                      << ",\"bytes\":" << bytes << ",\"messages\":" << i+1;
            print_samples(timings[i]);
          }
        }
      }
    }
  }
  char done = 1, peers[6];
  control(&done, peers, 1);
}
