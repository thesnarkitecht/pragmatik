#include "registered_mesh.h"
#include <chrono>
#include <fstream>
#include <stdexcept>

RegisteredMesh::RegisteredMesh(int rank, jaccl::TCPAllGather& setup, void* buffer, uint32_t bytes)
    : rank_(rank), capacity_(bytes) {
  std::ifstream file("rdma-ports.txt");
  std::vector<std::string> names(6);
  for (int r = 0; r < 6; ++r) {
    for (int p = 0; p < 6; ++p) {
      std::string port;
      if (!(file >> port)) throw std::runtime_error("Incomplete six-rank port map");
      if (r == rank && p != rank) names[p] = port;
    }
  }
  ports_ = jaccl::create_connections(names);
  jaccl::Destination local[6]{}, all[6][6]{};
  for (int p = 0; p < 6; ++p) {
    if (p == rank) continue;
    auto& port = ports_[p];
    port.allocate_protection_domain();
    port.create_completion_queue(16);
    port.create_queue_pair();
    port.queue_pair_init();
    local[p] = port.info();
    auto& peer = peers_[p];
    peer.region.reset(jaccl::ibv().reg_mr(port.protection_domain, buffer, 6ull * bytes, IBV_ACCESS_LOCAL_WRITE));
    if (!peer.region) throw std::runtime_error("Could not register Metal shared memory");
    const uintptr_t base = reinterpret_cast<uintptr_t>(buffer);
    peer.from = {base + rank * bytes, bytes, peer.region->lkey};
    peer.into = {base + p * bytes, bytes, peer.region->lkey};
    peer.send.wr_id = 1;
    peer.send.sg_list = &peer.from;
    peer.send.num_sge = 1;
    peer.send.opcode = IBV_WR_SEND;
    peer.send.send_flags = IBV_SEND_SIGNALED;
    peer.receive.wr_id = 2;
    peer.receive.sg_list = &peer.into;
    peer.receive.num_sge = 1;
  }
  setup(reinterpret_cast<const char*>(local), reinterpret_cast<char*>(all), sizeof(local));
  for (int p = 0; p < 6; ++p) {
    if (p == rank) continue;
    ports_[p].queue_pair_rtr(all[p][rank]);
    ports_[p].queue_pair_rts();
  }
}

void RegisteredMesh::post_recv(int peer) {
  ibv_recv_wr* bad_recv = nullptr;
  if (ibv_post_recv(ports_[peer].queue_pair, &peers_[peer].receive, &bad_recv))
    throw std::runtime_error("Direct receive submission failed");
}

void RegisteredMesh::post_send(int peer) {
  ibv_send_wr* bad_send = nullptr;
  if (ibv_post_send(ports_[peer].queue_pair, &peers_[peer].send, &bad_send))
    throw std::runtime_error("Direct send submission failed");
}

void RegisteredMesh::exchange() {
  for (int p = 0; p < 6; ++p)
    if (p != rank_) post_recv(p);
  for (int p = 0; p < 6; ++p)
    if (p != rank_) post_send(p);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  unsigned seen[6]{};
  int remaining = 10;
  while (remaining) {
    for (int p = 0; p < 6; ++p) {
      if (p == rank_ || seen[p] == 3) continue;
      ibv_wc wc[2];
      int n = ibv_poll_cq(ports_[p].completion_queue, 2, wc);
      if (n < 0) throw std::runtime_error("Direct completion queue failed");
      for (int i = 0; i < n; ++i) {
        const auto id = wc[i].wr_id;
        if (wc[i].status != IBV_WC_SUCCESS || (id != 1 && id != 2) || (id & seen[p]))
          throw std::runtime_error("Unexpected direct RDMA completion");
        seen[p] |= id;
        --remaining;
      }
    }
    if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("Direct exchange timed out");
  }
}

void RegisteredMesh::prepare_broadcast(uint32_t bytes) {
  if (bytes < 4 || bytes > capacity_) throw std::invalid_argument("Invalid broadcast payload length");
  for (int p = 0; p < 6; ++p) {
    if (p == rank_ || (rank_ != 0 && p != 0)) continue;
    peers_[p].into.length = rank_ == 0 ? 4 : bytes;
    peers_[p].from.length = rank_ == 0 ? bytes : 4;
    post_recv(p);
  }
}

void RegisteredMesh::wait_peer(int peer, unsigned pending) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (pending) {
    ibv_wc wc[2];
    int n = ibv_poll_cq(ports_[peer].completion_queue, 2, wc);
    if (n < 0) throw std::runtime_error("Broadcast completion queue failed");
    for (int i = 0; i < n; ++i) {
      auto id = wc[i].wr_id;
      if (wc[i].status != IBV_WC_SUCCESS || (id != 1 && id != 2) || !(pending & id))
        throw std::runtime_error("Unexpected broadcast completion");
      pending &= ~id;
    }
    if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("Broadcast timed out");
  }
}

void RegisteredMesh::broadcast_and_wait(bool parallel) {
  for (int p = 1; p < 6; ++p) {
    post_send(p);
    if (!parallel) wait_peer(p, 3);
  }
  if (parallel) for (int p = 1; p < 6; ++p) wait_peer(p, 3);
}

void RegisteredMesh::wait_for_ready() {
  // Each receiver uses its four-byte reply lane for readiness, then for the GPU result.
  for (int peer = 1; peer < 6; ++peer) {
    wait_peer(peer, 2);
    post_recv(peer);
  }
}
