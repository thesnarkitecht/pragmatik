// Bounded GPU -> host collective -> GPU handoff on six physical Macs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "jaccl/jaccl.h"
#include "registered_mesh.h"
#include <chrono>
#include <iostream>
#include <stdexcept>

static void require(bool ok, NSString *message) {
  if (!ok) throw std::runtime_error(message.UTF8String ?: "Metal handoff failed");
}

static void finish(id<MTLCommandBuffer> cmd) {
  [cmd commit];
  [cmd waitUntilCompleted];
  require(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription);
}

static void dispatch(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> pipeline,
                     id<MTLBuffer> from, id<MTLBuffer> to, unsigned add, size_t count, size_t output_offset = 0) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:pipeline];
  [enc setBuffer:from offset:0 atIndex:0];
  [enc setBuffer:to offset:output_offset atIndex:1];
  [enc setBytes:&add length:sizeof(add) atIndex:2];
  [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
  [enc endEncoding];
}

void check_metal_handoff(const jaccl::Config& config, jaccl::TCPAllGather& control) {
 const int rank = config.get_rank();
 @autoreleasepool {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  require(dev != nil && dev.hasUnifiedMemory, @"A unified-memory Metal device is required");
  NSString *source = @R"METAL(
    #include <metal_stdlib>
    using namespace metal;
    kernel void produce(device const uint* state, device float* partial, constant uint& add,
                        uint i [[thread_position_in_grid]]) {
      uint rank = add / 16u, step = add % 16u, x = state[i];
      float large = 16777216.0f + 4.0f * float(x % 23u);
      partial[i] = rank == 0 ? large : rank == 1 ? float((x+step+i)%3u) :
                   rank == 2 ? -large : float(x+step+rank);
    }
    kernel void consume(device const float* total, device uint* state, constant uint& step,
                        uint i [[thread_position_in_grid]]) { state[i] = (uint(total[i]) + i + step) % 127u; }
    kernel void reduce_consume(device const float* slots, device uint* state, constant uint& step,
                               uint i [[thread_position_in_grid]], uint width [[threads_per_grid]]) {
      float sum = slots[i];
      for (uint rank = 1; rank < 6; ++rank) sum += slots[rank * width + i];
      state[i] = (uint(sum) + i + step) % 127u;
    }
  )METAL";
  NSError *error = nil;
  MTLCompileOptions *options = [MTLCompileOptions new];
  options.mathMode = MTLMathModeSafe;
  id<MTLLibrary> lib = [dev newLibraryWithSource:source options:options error:&error];
  require(lib != nil, error.localizedDescription);
  auto pipeline = [&](NSString *name) {
    NSError *issue = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&issue];
    require(ps != nil, issue.localizedDescription);
    return ps;
  };
  auto producer = pipeline(@"produce"), consumer = pipeline(@"consume"), reduce = pipeline(@"reduce_consume");
  id<MTLCommandQueue> queue = [dev newCommandQueue];
  require(queue != nil, @"Could not create Metal queue");
  constexpr unsigned layers = 8, trials = 11;
  for (const size_t count : {8192u, 16384u, 65536u}) {
    const size_t bytes = count * sizeof(float);
    auto buffer = [&]() { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
    auto state = buffer(), partial = buffer(), total = buffer();
    id<MTLBuffer> slots = [dev newBufferWithLength:6*bytes options:MTLResourceStorageModeShared];
    require(state && partial && total && slots, @"Could not allocate shared buffers");
    // The driver has a limited number of queue pairs per physical port.
    // Bracket the direct measurements with production trials on the same fabric.
    for (unsigned phase = 0; phase < 3; ++phase) {
     const bool direct = phase == 1;
     char ready = 1, all_ready[6];
     control(&ready, all_ready, 1);
     std::shared_ptr<jaccl::Group> group;
     std::unique_ptr<RegisteredMesh> mesh;
     if (direct) mesh = std::make_unique<RegisteredMesh>(rank, control, slots.contents, static_cast<uint32_t>(bytes));
     else group = jaccl::init(config, true);
     const unsigned first = phase == 2 ? trials / 2 : 0;
     const unsigned stop = phase == 0 ? trials / 2 : trials;
     for (unsigned sample = 0; sample < stop - first + 2; ++sample) {
      const unsigned trial = first + sample;
      for (unsigned order = 0; order < (direct ? 1u : 2u); ++order) {
       @autoreleasepool {
        const unsigned mode = direct ? 2 : (trial + order) % 2;
        const bool events = mode != 0;
        const unsigned seed = trial;
        uint32_t *values = static_cast<uint32_t*>(state.contents);
        for (size_t i = 0; i < count; ++i) values[i] = (seed + i) % 127;
        id<MTLSharedEvent> produced = [dev newSharedEvent], returned = [dev newSharedEvent];
        require(produced && returned, @"Could not allocate shared events");
        char marker = 1, peers[6];
        control(&marker, peers, 1);
        const auto start = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        for (unsigned step = 1; step <= layers; ++step) {
          dispatch(cmd, producer, state, direct ? slots : partial, rank * 16 + step, count,
                   direct ? rank * bytes : 0);
          if (events) {
            [cmd encodeSignalEvent:produced value:step];
            [cmd encodeWaitForEvent:returned value:step];
          } else {
            finish(cmd);
            group->all_sum(partial.contents, total.contents, bytes, jaccl::Float32);
            cmd = [queue commandBuffer];
          }
          dispatch(cmd, direct ? reduce : consumer, direct ? slots : total, state, step, count);
        }
        if (events) {
          [cmd commit];
          try {
            for (unsigned step = 1; step <= layers; ++step) {
              require([produced waitUntilSignaledValue:step timeoutMS:5000], @"Metal producer timed out");
              if (direct) mesh->exchange();
              else group->all_sum(partial.contents, total.contents, bytes, jaccl::Float32);
              returned.signaledValue = step;
            }
          } catch (...) {
            returned.signaledValue = layers;
            throw;
          }
          [cmd waitUntilCompleted];
          require(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription);
        } else {
          finish(cmd);
        }
        const double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        for (size_t i = 0; i < count; ++i) {
          uint32_t expected = (seed + i) % 127;
          for (unsigned step = 1; step <= layers; ++step) {
            const float large = 16777216.0f + 4.0f * (expected % 23);
            float sum = (large + static_cast<float>((expected + step + i) % 3)) - large;
            for (unsigned rank = 3; rank < 6; ++rank) sum += static_cast<float>(expected + step + rank);
            expected = (static_cast<uint32_t>(sum) + i + step) % 127;
          }
          if (values[i] != expected) throw std::runtime_error("Incorrect Metal/transport handoff");
        }
        if (sample >= 2)
          std::cout << "{\"op\":\"metal_handoff\",\"rank\":" << rank << ",\"trial\":" << trial-1
                    << ",\"bytes\":" << bytes << ",\"steps\":" << layers << ",\"mode\":\""
                    << (direct ? "registered_mesh" : events ? "shared_event" : "split") << "\",\"wall_us\":" << us << "}" << std::endl;
       }
      }
     }
    }
  }
 }
}

// The sender's clock covers GPU production through receipt of a value formed on each peer GPU.
void check_gpu_broadcast(const jaccl::Config& config, jaccl::TCPAllGather& control) {
 @autoreleasepool {
  const int rank = config.get_rank();
  constexpr unsigned stride = 256 * 1024;
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  require(device && device.hasUnifiedMemory, @"Expected a unified-memory Metal device");
  id<MTLBuffer> slots = [device newBufferWithLength:6*stride options:MTLResourceStorageModeShared];
  id<MTLBuffer> inputs = [device newBufferWithLength:stride options:MTLResourceStorageModeShared];
  id<MTLCommandQueue> queue = [device newCommandQueue];
  require(slots && inputs && queue, @"Could not allocate broadcast resources");
  NSError* error = nil;
  NSString* source = @R"METAL(
    #include <metal_stdlib>
    using namespace metal;
    kernel void map_value(device const uint *input, device uint *output, constant uint &salt,
                          uint i [[thread_position_in_grid]]) {
      output[i] = (input[i] ^ salt) + i*17u;
    }
  )METAL";
  id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
  require(lib != nil, error.localizedDescription);
  id<MTLComputePipelineState> map = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"map_value"] error:&error];
  require(map != nil, error.localizedDescription);
  RegisteredMesh mesh(rank, control, slots.contents, stride);
  for (const unsigned bytes : {4u, 32768u, stride}) {
    const unsigned count = bytes / sizeof(uint32_t);
    for (unsigned trial = 0; trial < 15; ++trial) {
      for (unsigned order = 0; order < 3; ++order) {
       @autoreleasepool {
        const unsigned mode = (trial + order) % 3;
        const bool parallel = mode != 0;
        const bool prequeued = mode == 2 && rank != 0;
        const uint32_t nonce = ((trial*3u+order)*1234789u) ^ bytes;
        auto seed = [&](unsigned i) { return (i * 2654435761u) ^ nonce; };
        auto from_root = [&](unsigned i) { return (seed(i) ^ 99u) + i * 17u; };
        auto expected = [&](unsigned i, int peer) { return (from_root(i) ^ (1000u+peer)) + i*17u; };
        if (rank == 0) {
          auto* src = static_cast<uint32_t*>(inputs.contents);
          for (unsigned i = 0; i < count; ++i) src[i] = seed(i);
        }
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLSharedEvent> arrived = nil;
        if (prequeued) {
          arrived = [device newSharedEvent];
          require(arrived != nil, @"Could not create broadcast event");
          [cmd encodeWaitForEvent:arrived value:1];
        }
        dispatch(cmd, map, rank == 0 ? inputs : slots, slots, rank == 0 ? 99u : 1000u + rank,
                 count, rank * stride);
        if (prequeued) [cmd commit];
        mesh.prepare_broadcast(bytes);
        char marker = 1, peers[6];
        control(&marker, peers, 1);
        const auto released = std::chrono::steady_clock::now();
        auto* values = static_cast<uint32_t*>(slots.contents);
        if (rank == 0) {
          mesh.wait_for_ready();
          for (int peer = 1; peer < 6; ++peer)
            if (values[peer * stride / 4] != (nonce ^ (500u+peer))) throw std::runtime_error("Stale GPU peer readiness");
        } else {
          values[rank * stride / 4] = nonce ^ (500u+rank);
          mesh.acknowledge_broadcast();
        }
        const auto start = std::chrono::steady_clock::now();
        const double readiness_us = std::chrono::duration<double,std::micro>(start-released).count();
        double producer_us = 0;
        if (rank == 0) {
          finish(cmd);
          producer_us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
          mesh.broadcast_and_wait(parallel);
        } else {
          mesh.receive_broadcast();
          if (prequeued) {
            arrived.signaledValue = 1;
            [cmd waitUntilCompleted];
            require(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription);
          } else finish(cmd);
          mesh.acknowledge_broadcast();
        }
        const double us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        if (rank == 0) {
          for (int peer = 1; peer < 6; ++peer)
            if (values[peer * stride / 4] != expected(0, peer)) throw std::runtime_error("Invalid GPU acknowledgment");
          if (trial >= 2)
            std::cout << "{\"op\":\"gpu_broadcast\",\"bytes\":" << bytes << ",\"trial\":" << trial-1
                      << ",\"mode\":\"" << (mode == 2 ? "parallel_prequeued" : parallel ? "parallel" : "serial")
                      << "\",\"gpu_receipts\":5,\"producer_us\":" << producer_us << ",\"readiness_us\":" << readiness_us
                      << ",\"inclusive_us\":" << us+readiness_us << ",\"wall_us\":" << us << "}" << std::endl;
        } else {
          for (unsigned i = 0; i < count; ++i)
            if (values[rank * stride / 4 + i] != expected(i,rank)) throw std::runtime_error("Corrupted GPU broadcast payload");
        }
       }
      }
    }
  }
 }
}
