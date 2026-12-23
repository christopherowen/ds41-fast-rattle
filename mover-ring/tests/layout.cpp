// Prints where everything in the slab lies, for the test in `layout.rs`:
// `g++ -std=c++20 -I$DS41 layout.cpp && ./a.out > FILE`.
#include "src/gpu_direct_ring.cpp"

int main() {
    using namespace ds41::comm;
    using C = GpuDirectRingControl;
    using S = GpuDirectRingSlot;
    GpuDirectRingAllocator slab;
    GpuDirectRingSlabConfig config;
    config.prefer_cu_mem_host_numa = false; config.allow_cuda_mapped_fallback = false;
    if (!slab.allocate_ring_slab(config)) return 1;
    const C& c = *slab.control_host();
    const auto at = [&](const uint8_t* p) { return size_t(p - static_cast<const uint8_t*>(slab.slab_host_ptr())); };
    for (size_t offset : {
             sizeof(C), sizeof(S), offsetof(C, gpu_seq_counter), offsetof(C, initial_seq), offsetof(C, self_rank),
             offsetof(C, world_size), offsetof(C, num_slots), offsetof(C, fault), offsetof(C, direct_mr_enabled),
             offsetof(C, rsbal_enabled), offsetof(C, rsbal_min_bytes), offsetof(C, slab_bytes),
             offsetof(C, layout_checksum), offsetof(C, slots), offsetof(S, gpu_ready_seq), offsetof(S, cpu_done_seq),
             offsetof(S, status), offsetof(S, last_wire_rounds), offsetof(S, op), offsetof(S, flags),
             offsetof(S, elem_count), offsetof(S, dtype_bytes), offsetof(S, reserved0), offsetof(S, tx_buf),
             offsetof(S, rx_buf), offsetof(S, aux_buf), offsetof(S, dev_tx_buf), offsetof(S, dev_rx_buf),
             offsetof(S, dev_aux_buf), offsetof(S, tx_capacity_bytes), offsetof(S, rx_capacity_bytes),
             offsetof(S, aux_capacity_bytes), offsetof(S, send_done_seq), offsetof(S, local_aux_ready_seq),
             offsetof(S, peer_rx_flag), offsetof(S, peer_rx_flag_r1), offsetof(S, phase_ready_flag),
             offsetof(S, gpu_wave_ready_seq), offsetof(S, local_wave_aux_ready_seq), offsetof(S, peer_wave_rx_flag),
             offsetof(S, peer_wave_rx_flag_r1), slab.slab_bytes(), at(c.slots[0].tx_buf), at(c.slots[2].tx_buf),
             at(c.slots[0].rx_buf[0]), at(c.slots[1].rx_buf[2]), at(c.slots[0].aux_buf), at(c.slots[2].aux_buf)})
        printf("%zu\n", offset);
    printf("%llu\n", (unsigned long long)slab.layout_checksum());
}
