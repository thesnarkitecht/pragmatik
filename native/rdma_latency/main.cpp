#include "jaccl/jaccl.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>
#include <unistd.h>
#include <pthread/qos.h>
#include "preposted.h"
#include "bandwidth.h"

#if defined(ERGO_METAL_HANDOFF)
void check_gpu_broadcast(const jaccl::Config&, jaccl::TCPAllGather&);
void check_metal_handoff(const jaccl::Config&, jaccl::TCPAllGather&);
#endif

using Clock = std::chrono::steady_clock;
using Samples = std::vector<double>;

double micros(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

void print_samples(const Samples& values) {
  std::cout << ",\"samples_us\":[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << values[i];
  }
  std::cout << "]}" << std::endl;
}

void check_pairs(jaccl::Group& group, jaccl::TCPAllGather& control) {
  // A separate control socket keeps every RDMA queue exclusive to the timed pair.
  auto rendezvous = [&]() {
    char marker = 1;
    char peers[6];
    control(&marker, peers, 1);
  };
  for (int a = 0; a < group.size(); ++a) {
    for (int b = a + 1; b < group.size(); ++b) {
      rendezvous();
      Samples samples;
      for (int t = 0; t < 107; ++t) {
        const uint32_t request = (a * 16 + b) * 107 + t;
        uint32_t reply = 0;
        if (group.rank() == a) {
          auto start = Clock::now();
          group.send(&request, sizeof(request), b);
          group.recv(&reply, sizeof(reply), b);
          if (t >= 6) samples.push_back(micros(start));
          if (reply != (request ^ 0xabcd)) throw std::runtime_error("Incorrect peer reply");
        } else if (group.rank() == b) {
          group.recv(&reply, sizeof(reply), a);
          if (reply != request) throw std::runtime_error("Incorrect peer request");
          reply ^= 0xabcd;
          group.send(&reply, sizeof(reply), a);
        }
      }
      if (group.rank() == a) {
        std::cout << "{\"op\":\"ping_pong\",\"a\":" << a << ",\"b\":" << b << ",\"bytes\":4";
        print_samples(samples);
      }
    }
  }
  rendezvous();
}

// An order-sensitive, position-dependent sum. A wrong reduction order, stale
// packet or swapped shard must be detectable, including on the uneven tail.
float contribution(int rank, size_t i) {
  const float large = 16777216.0f + 4.0f * static_cast<float>(i % 997);
  if (rank == 0) return large;
  if (rank == 1) return static_cast<float>((i * 13 + i / 997) % 3);
  if (rank == 2) return -large;
  return static_cast<float>((i * (rank + 1) + i / 59 + rank) % 251) * 0.125f;
}

extern "C" void ergo_rdma_set_profile(int);
extern "C" int ergo_rdma_protocol_version() __attribute__((weak_import));

void check_sum(jaccl::Group& group, jaccl::TCPAllGather& control, size_t bytes, int profile = -1) {
  const size_t count = bytes / sizeof(float);
  std::vector<float> in(count), expected(count), out(count);
  for (size_t i = 0; i < count; ++i) {
    in[i] = contribution(group.rank(), i);
    float x = contribution(0, i);
    for (int r = 1; r < group.size(); ++r) x += contribution(r, i);
    expected[i] = x;
  }
  auto check = [&](const char* phase) {
    char failed = std::memcmp(out.data(), expected.data(), bytes) != 0;
    char flags[6];
    if (failed) {
      size_t i = std::mismatch(out.begin(), out.end(), expected.begin()).first - out.begin();
      if (i < count) std::cerr << phase << " rank " << group.rank() << " at " << bytes
                              << " bytes, element " << i << ": got " << out[i] << ", expected " << expected[i] << std::endl;
    }
    control(&failed, flags, 1);
    if (std::any_of(flags, flags + group.size(), [](char x) {return x != 0;})) {
      throw std::runtime_error("Unmatched ordered reduction");
    }
  };
  out = in;
  group.all_sum(out.data(), out.data(), bytes, jaccl::Float32);
  check("in_place");
  Samples samples;
  const int repetitions = bytes <= 512 * 1024 ? 41 : 15;
  for (int i = -4; i < repetitions; ++i) {
    auto start = Clock::now();
    group.all_sum(in.data(), out.data(), bytes, jaccl::Float32);
    if (i >= 0) samples.push_back(micros(start));
  }
  check("timed");
  std::cout << "{\"op\":\"all_sum\",\"profile\":" << profile << ",\"rank\":" << group.rank()
            << ",\"bytes\":" << bytes << ",\"ordered_fp32_exact\":true";
  print_samples(samples);
}

int main() {
  try {
    alarm(150);  // Bound every rank independently if a peer disconnects.
    if (std::getenv("ERGO_PROBE_INTERACTIVE") &&
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) != 0) {
      throw std::runtime_error("Could not set the requested timing-thread QoS");
    }
    auto config = jaccl::Config::from_env();
    auto control = std::make_shared<jaccl::TCPAllGather>(
        config.get_rank(), config.get_size(), config.get_coordinator().c_str());
    config.set_all_gather([&](const char* input, char* output, size_t n) {
      (*control)(input, output, n);
    });
    auto group = jaccl::init(config, true);
    if (group->size() != 6) throw std::runtime_error("Expected six physical ranks");
    std::cout << std::fixed << std::setprecision(3);
    bool wrong_peer = false;
    for (int pass = 0; pass < 3; ++pass) {
      const int local = 100 + group->rank() + 10 * pass;
      int peers[6] = {};
      group->all_gather(&local, peers, sizeof(local));
      std::cout << "{\"op\":\"rank_map\",\"rank\":" << group->rank()
                << ",\"pass\":" << pass << ",\"peers\":[";
      for (int i = 0; i < 6; ++i) {
        std::cout << (i ? "," : "") << peers[i];
        wrong_peer |= peers[i] != 100 + i + 10 * pass;
      }
      std::cout << "]}" << std::endl;
    }
    if (std::getenv("ERGO_PROBE_MAP_ONLY")) {
      std::cout << "{\"complete_rank\":" << group->rank() << "}" << std::endl;
      return 0;
    }
    char bad = wrong_peer, all_bad[6];
    (*control)(&bad, all_bad, 1);
    if (std::any_of(all_bad, all_bad + 6, [](char x) {return x != 0;})) {
      throw std::runtime_error("Physical peer IDs disagree with the hostfile; run --write-hostfile");
    }
    if (std::getenv("ERGO_PROBE_PREPOST") || std::getenv("ERGO_PROBE_CREDITS")) {
      const int rank = group->rank();
      group.reset();
      preposted::rendezvous(*control);
      preposted::run(rank, *control);
      std::cout << "{\"complete_rank\":" << rank << "}" << std::endl;
      return 0;
    }
    if (std::getenv("ERGO_PROBE_PROTOCOL")) {
      if (!ergo_rdma_protocol_version || ergo_rdma_protocol_version() != 2)
        throw std::runtime_error("The protocol comparison requires the version 2 transport");
      for (size_t bytes : {65536, 98304, 131068, 131072, 163840, 196608, 229376, 262144,
                           262156, 294912, 327680, 393216, 458752, 524288, 524292, 1048576}) {
        for (int profile : {1, 2, 2, 1}) {
          ergo_rdma_set_profile(profile);
          check_sum(*group, *control, bytes, profile);
        }
      }
      std::cout << "{\"complete_rank\":" << group->rank() << "}" << std::endl;
      return 0;
    }
    if (std::getenv("ERGO_PROBE_HANDOFF") || std::getenv("ERGO_PROBE_BROADCAST")) {
#if defined(ERGO_METAL_HANDOFF)
      if (!ergo_rdma_protocol_version || ergo_rdma_protocol_version() != 2)
        throw std::runtime_error("The Metal comparison requires the version 2 transport");
      ergo_rdma_set_profile(2);
      group.reset();
      if (std::getenv("ERGO_PROBE_BROADCAST")) check_gpu_broadcast(config, *control);
      else check_metal_handoff(config, *control);
      std::cout << "{\"complete_rank\":" << config.get_rank() << "}" << std::endl;
      return 0;
#else
      throw std::runtime_error("Use the Metal handoff diagnostic binary");
#endif
    }
    if (std::getenv("ERGO_PROBE_BANDWIDTH")) {
      check_bandwidth(*group, *control);
      std::cout << "{\"complete_rank\":" << group->rank() << "}" << std::endl;
      return 0;
    }
    if (std::getenv("ERGO_PROBE_PAIRS")) check_pairs(*group, *control);
    for (size_t bytes : {4, 256, 4096, 32768, 65536, 131072, 262144, 262156,
                         524288, 1048576, 2097152, 8388608, 16777216, 16777244}) {
      check_sum(*group, *control, bytes);
    }
    group->barrier();
    std::cout << "{\"complete_rank\":" << group->rank() << "}" << std::endl;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
