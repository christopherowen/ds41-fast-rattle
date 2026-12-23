# `mover/src/ring.rs`.

same.line(r'(ring sum_mix_draft \()d_sub_out, ', r'\1',
          "the drafter's rows are in the ring's memory, and nobody reads this")
same.anywhere(r'ring sum_mix_draft ', "`hooks.hpp` says it before the ranks wait for the rows, and it runs after that")

same.only('rust', r'^(allocate|fill) .*\bring_(control|state) ', "`hooks.hpp` has the ring's memory, before any phase")

# Whoever ports the drafter takes this out. The last sum goes to the heads.
same.covers('draft_[14]', r'^[|>] (record|wait) ev_(dspark_mhc|aux_idle)|^[|>] ring sum_mix_draft(?!.*mtp\.2\.norm)|'
            r'^(capture|captured|ready|run) graph')
for side in 'cpp', 'rust':
    same.only(side, '.*', "only the sums of the first drafts are there", 'draft_(?![14]$).*')
