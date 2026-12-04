// Diagnostic six-peer exchange. RDMA reads/writes the same allocation Metal uses.
#pragma once
#include "jaccl/rdma.h"
#include <array>
#include <memory>

class RegisteredMesh {
 public:
  RegisteredMesh(int rank, jaccl::TCPAllGather& setup, void* buffer, uint32_t bytes_per_rank);
  RegisteredMesh(const RegisteredMesh&) = delete;
  RegisteredMesh& operator=(const RegisteredMesh&) = delete;
  void exchange();
  void prepare_broadcast(uint32_t bytes);
  void wait_for_ready();
  void broadcast_and_wait(bool parallel);
  void receive_broadcast() { wait_peer(0, 2); }
  void acknowledge_broadcast() { post_send(0); wait_peer(0, 1); }

 private:
  struct Deregister {
    void operator()(ibv_mr* region) const { jaccl::ibv().dereg_mr(region); }
  };
  struct Peer {
    std::unique_ptr<ibv_mr, Deregister> region;
    ibv_sge from{}, into{};
    ibv_send_wr send{};
    ibv_recv_wr receive{};
  };
  int rank_;
  uint32_t capacity_;
  void post_recv(int peer);
  void post_send(int peer);
  void wait_peer(int peer, unsigned pending);
  std::vector<jaccl::Connection> ports_;
  std::array<Peer, 6> peers_;
};
