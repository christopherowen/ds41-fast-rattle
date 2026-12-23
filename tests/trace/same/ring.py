# `mover/src/ring.rs`.

same.line(r'(ring sum_mix_draft \()d_sub_out, ', r'\1',
          "the drafter's rows are in the ring's memory, and nobody reads this")
same.anywhere(r'ring sum_mix_draft ', "`hooks.hpp` says it before the ranks wait for the rows, and it runs after that")

same.only('rust', r'^(allocate|fill) .*\bring_(control|state) ', "`hooks.hpp` has the ring's memory, before any phase")
