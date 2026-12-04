// A causally dependent echo with receives posted before the timed send.
#pragma once
#include "jaccl/rdma.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>

namespace preposted {
inline void rendezvous(jaccl::TCPAllGather& control) {
  char marker = 1, markers[6];
  control(&marker, markers, 1);
}

inline void complete(jaccl::Connection& conn, bool send, bool recv) {
  while (send || recv) {
    ibv_wc wc[2];
    const int count = conn.poll(static_cast<int>(send) + static_cast<int>(recv), wc);
    if (count < 0) throw std::runtime_error("Could not poll the echo queue");
    for (int i = 0; i < count; ++i) {
      if (wc[i].status != IBV_WC_SUCCESS) throw std::runtime_error("Echo completion failed");
      if (wc[i].wr_id == SEND_WR && send) send = false;
      else if (wc[i].wr_id == RECV_WR && recv) recv = false;
      else throw std::runtime_error("Unexpected echo completion");
    }
  }
}

inline void post(jaccl::Connection& conn, jaccl::SharedBuffer& buf, bool send, unsigned bytes, unsigned offset = 0) {
  auto entry = buf.to_scatter_gather_entry(conn.protection_domain);
  if (offset + bytes > entry.length) throw std::runtime_error("Echo buffer registration too small");
  entry.addr += offset;
  entry.length = bytes;
  int status;
  if (send) {
    ibv_send_wr wr{}, *bad = nullptr;
    wr.wr_id = SEND_WR;
    wr.sg_list = &entry;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    status = ibv_post_send(conn.queue_pair, &wr, &bad);
  } else {
    ibv_recv_wr wr{}, *bad = nullptr;
    wr.wr_id = RECV_WR;
    wr.sg_list = &entry;
    wr.num_sge = 1;
    status = ibv_post_recv(conn.queue_pair, &wr, &bad);
  }
  if (status) throw std::runtime_error("Could not post echo buffer: " + std::to_string(status));
}

inline void run(int rank, jaccl::TCPAllGather& control) {
  const bool credits = std::getenv("ERGO_PROBE_CREDITS") != nullptr;
  const bool tiny = std::getenv("ERGO_PROBE_TINY") != nullptr;
  const unsigned bytes = (tiny || credits) ? 4 : 4096;
  std::ifstream ports("rdma-ports.txt");
  std::string matrix[6][6];
  for (auto& row : matrix) for (auto& port : row) {
    if (!(ports >> port)) throw std::runtime_error("Missing RDMA port map");
  }
  for (int a = 0; a < 6; ++a) {
    for (int b = a + 1; b < 6; ++b) {
      const bool active = rank == a || rank == b;
      const int peer = rank == a ? b : a;
      std::vector<jaccl::Connection> conns;
      std::unique_ptr<jaccl::SharedBuffer> rx, tx;
      jaccl::Destination local{}, peers[6]{};
      if (active) {
        conns = jaccl::create_connections({matrix[rank][peer]});
        auto& conn = conns[0];
        conn.allocate_protection_domain();
        conn.create_completion_queue(16);
        conn.create_queue_pair();
        rx = std::make_unique<jaccl::SharedBuffer>(4096);
        tx = std::make_unique<jaccl::SharedBuffer>(4096);
        rx->register_to_protection_domain(conn.protection_domain);
        tx->register_to_protection_domain(conn.protection_domain);
        std::memset(tx->data<void>(), 0, 4096);
        conn.queue_pair_init();
        local = conn.info();
      }
      control(reinterpret_cast<const char*>(&local), reinterpret_cast<char*>(peers), sizeof(local));
      if (active) {
        conns[0].queue_pair_rtr(peers[peer]);
        conns[0].queue_pair_rts();
      }
      constexpr int warmups = 12, repeats = 101, rounds = warmups + repeats;
      const int batches = credits ? 4 : 1;
      for (int batch = 0; batch < batches; ++batch) {
        const int depth = credits && (batch == 1 || batch == 2) ? 4 : 1;
        // Every four-byte receive slot starts on a separate cache line.
        auto offset = [&](int step) { return static_cast<unsigned>(step % depth) * 64; };
        if (active) for (int slot = 0; slot < depth; ++slot)
          post(conns[0], *rx, false, bytes, offset(slot));
        rendezvous(control);
        if (!active) continue;
        auto& conn = conns[0];
        std::vector<double> times;
        for (int i = 0; i < rounds; ++i) {
          uint32_t value = ((a * 16 + b) * batches + batch) * rounds + i;
          auto received = rx->data<uint32_t>() + offset(i)/sizeof(uint32_t);
          auto replenish = [&] {
            if (i + depth < rounds) post(conn, *rx, false, bytes, offset(i));
          };
          if (rank == a) {
            *tx->data<uint32_t>() = value;
            auto begin = std::chrono::steady_clock::now();
            post(conn, *tx, true, bytes);
            complete(conn, true, true);
            auto elapsed = std::chrono::steady_clock::now() - begin;
            if (*received != (value ^ 0xabcdU)) throw std::runtime_error("Stale preposted echo");
            if (i >= warmups) times.push_back(std::chrono::duration<double, std::micro>(elapsed).count());
            replenish();
          } else {
            complete(conn, i > 0, true);
            if (*received != value) throw std::runtime_error("Stale preposted request");
            if (depth == 1) replenish();
            *tx->data<uint32_t>() = value ^ 0xabcdU;
            post(conn, *tx, true, bytes);
            if (depth > 1) replenish();
          }
        }
        if (rank == b) complete(conn, true, false);
        if (rank == a) {
          std::cout << "{\"op\":\"" << (credits ? "credit_echo" : "preposted_echo")
                    << "\",\"a\":" << a << ",\"b\":" << b << ",\"depth\":" << depth
                    << ",\"batch\":" << batch << ",\"bytes\":4,\"submitted_bytes\":" << bytes << ",\"samples_us\":[";
          for (size_t i = 0; i < times.size(); ++i) std::cout << (i ? "," : "") << times[i];
          std::cout << "]}" << std::endl;
        }
      }
      rendezvous(control);
    }
  }
}
} // namespace preposted
