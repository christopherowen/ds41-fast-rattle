#!/bin/bash
# In the container: both.sh BUILT OBJ PTX TRACED FOLDER [LENGTHS] lets the mover and ds41-fast with the patch write
# their digests without a GPU, as each of the four ranks, and compares them with `first.py`.
#
# BUILT and OBJ are from `LIVE=1 tests/trace/build.sh ORIG OBJ BUILT`, where ORIG has the patch. PTX is from
# `tests/ptx/original.sh`: OBJ has PTX too, but that isn't optimized. It multiplies and adds in two steps where a Spark
# does it in one, so that now and then a number is another one. TRACED is the program of the mover's crate. FOLDER gets
# the packs and the logs. The prompts have 4 and 48 tokens, or LENGTHS.
#
# On both sides the kernels run that make the streams from the tokens, add to them, and hand them to other ranks or to
# the head. The others leave zeros, and what a sum over the ranks brings is made up: see `sums.cpp`. So each row and
# each layer has its own numbers, and both programs get the same if they take the same rows at the same places. This
# doesn't show that the numbers of a Spark will be the same. From 640 tokens on the ranks swap rows. Here each gets its
# own ones back, so there each rank is compared only with the same rank of the other program.
#
# AS=cpp or AS=rust runs only one of the two, for one that has changed. With it, SPOIL=214958080:8,90 changes a number
# after layer 6 of the shortest prompt in both turns, see `spoils` in `recorder.cpp`. Then it has to say DIFFERS there.
set -e
[ -z "$SPOIL" ] || [ -n "$AS" ] ||
    { echo "SPOIL needs AS: a number that changes on both sides shows nothing" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); trace=$here/../trace
built=$(realpath "$1"); obj=$(realpath "$2"); ptx=$(realpath "$3"); traced=$(realpath "$4"); folder=$(realpath -m "$5")
lengths=${6:-4,48}
mkdir -p "$folder/obj"
# Each run of nvcc puts a number of its own into the names of the kernels.
number() { grep -oE -m1 '_GLOBAL__N__[0-9a-f]{8}_19_ds41_tp4' "$1" | head -1; }
[ -f "$folder/obj/runtime.o.ptx" ] || sed "s/$(number "$ptx/runtime.ptx")/$(number "$obj/runtime.o.ptx")/g" \
    "$ptx/runtime.ptx" > "$folder/obj/runtime.o.ptx"
# None of these kernels run here, but the stand-in looks for each. The second file is there since v0.20.0.
cp "$obj/vision.o.ptx" "$folder/obj/"
[ ! -f "$obj/kinds.o.ptx" ] || cp "$obj/kinds.o.ptx" "$folder/obj/"
for rank in 0 1 2 3; do
    pack=$folder/$lengths.$rank.ds41
    [ -f "$pack" ] || python3 "$trace/fake_pack.py" "$pack" $rank "$lengths"
done
rust=embed_tokens,balance_mixes,update_mix_and_quantize,mix_and_quantize,update_streams,update_wide_and_norm_exact
rust+=,update_twice,project_and_norm,start_layer,between_halves,between_halves_and_norm_later,end_layer,deal_streams
rust+=,gather_streams,pack_streams_and_mixes,unpack_streams_and_mixes,mix_and_norm,mix_and_norm_early
rust+=,mix_norm_quantize,inverse_rms
cpp=rt_embed_mhc_init_kernel,rt_mhc_split_sinkhorn_kernel,rt_mhc_prefill_premix_kernel,rt_mhc_post_update_kernel
cpp+=,rt_mhc_post_update_next_fused_p13e_kernel,rt_mhc_post_update_skip_h4b_kernel
cpp+=,rt_mhc_project_and_pre_mix_fused_hilo_kernel,rt_mhc_p21b_128t_kernel,rt_cyclic4_pack_block_to_c4_h4_kernel
cpp+=,rt_cyclic4_unpack_block_to_c4_h4_kernel,rt_cyclic4_pack_h4_pm_kernel,rt_cyclic4_unpack_h4_pm_kernel
cpp+=,rt_mhc_pre_mix_rmsnorm_kernel,rt_mhc_rsqrt_kernel
for side in ${AS:-rust cpp}; do
    if [ $side = rust ]; then live=$rust; program=$traced; else live=$cpp; program=$built/original; fi
    export SET="TRACE_SUMS=1 TRACE_NO_COPIES=1 TRACE_COPIED=8388608 TRACE_LIVE=$live"
    SET+=" TRACE_PROMPTS=$lengths TRACE_DIGESTS=1 TRACE_SPOIL=$SPOIL"
    python3 "$trace/ranks.py" bash -c "SET=\"\$SET TRACE_RAN=$folder/$side.{rank}.ran\" bash $trace/run.sh \
        $built $folder/obj $folder/$lengths.{rank}.ds41 $folder/$side.{rank}.txt $program 2> $folder/$side.{rank}.log"
done
python3 "$here/first.py" both "$folder/rust.{rank}.log" "$folder/cpp.{rank}.log" --prompts "$lengths" --alone
