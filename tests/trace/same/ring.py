# `mover/src/ring.rs`.

same.line(r'(ring sum_mix_draft \()d_sub_out, ', r'\1',
          "the drafter's rows are in the ring's memory, and nobody reads this")
same.anywhere(r'ring sum_mix_draft ', "`hooks.hpp` says it before the ranks wait for the rows, and it runs after that")

same.line(r'^allocate (ring_control|ring_state) .*?(\d+)$', r'allocate device \1 \2',
          "`hooks.hpp` stands in for the ring, as `Told` does here, and names this memory itself")
same.only('rust', r'^fill ring_(control|state) ', "`hooks.hpp` leaves it as it is")
same.line('^ring probe ', 'ring check ',
          "`check` also stops the ring after an error, and here the mover ends then anyway")
