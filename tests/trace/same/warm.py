# `Order::Warm`: `warm` in `mover/src/passes.rs`.

same.line(r'^ring gather_host \(38\)', 'ring gather_host (32)', "another agreement: the layers have one form, and "
          "cuBLASLt has to have the same ways on all ranks")
same.only('cpp', r'^ring (gather_host \(8\)|vote \(1\))$|^allocate device d_cqsp64_topk_phys ',
          "the buffer is there from the start, and without it a rank doesn't start", 'warm')
same.only('rust', r'^ring vote \(1\)$', "instead of the last 8 bytes", 'warm')
