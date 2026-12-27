; SMT2 proof for TP2 (W = 2) sharded QKV + 5+5 mHC layout, bounds, alignment,
; and bijective unpack indexing (norm_projections_tp2_early & unpack_qkv_tp2).
; Check with: z3 tools/tp2_shard_qkv.smt2 (every check-sat must return unsat).
(set-logic QF_NIA)

; Model constants (DeepSeek v4.1 / ds41).
(define-fun QUERY () Int 1280)
(define-fun HEAD_WIDTH () Int 512)
(define-fun HIDDEN () Int 5120)
(define-fun SCALED () Int 32)
(define-fun RING_SLOT_BYTES () Int 12582912) ; 12 MiB

; TP2 per-rank widths and Quad counts (1 Quad = 16 B = 8 bf16).
(define-fun Q_TP2 () Int (div QUERY 2))       ; 640
(define-fun KV_TP2 () Int (div HEAD_WIDTH 2)) ; 256
(define-fun Q_QUADS () Int (div Q_TP2 8))     ; 80
(define-fun KV_QUADS () Int (div KV_TP2 8))   ; 32
(define-fun MHC_GROUPS () Int 5)
(define-fun MHC_COLS () Int 24)
(define-fun MHC_U16 () Int (* MHC_GROUPS MHC_COLS 2)) ; 240 u16 = 480 B/row

; ---------------------------------------------------------------------------
; 1. Row-shard disjointness, full coverage, and 32-row FP8 scale boundaries.
; ---------------------------------------------------------------------------
(push)
(assert (or
  (not (= (mod Q_TP2 SCALED) 0))
  (not (= (mod KV_TP2 SCALED) 0))
  (not (= (* 2 Q_TP2) QUERY))
  (not (= (* 2 KV_TP2) HEAD_WIDTH))
  (not (= (mod (+ Q_TP2 KV_TP2) 8) 0))
  (not (= (div (+ Q_TP2 KV_TP2) 8) 112))
  (not (= (* 3 20) 60))
  (not (= (+ 112 60) 172))
))
(check-sat) ; expected: unsat
(pop)

; ---------------------------------------------------------------------------
; 2. RDMA payload alignment, non-overlap of QKV and mHC regions, and 12 MiB fit
;    for every m in 1..=128 (QKV) and m in 1..=8 (QKV + 5+5 mHC).
; ---------------------------------------------------------------------------
(push)
(declare-const m Int)
(assert (and (<= 1 m) (<= m 128)))
(define-fun qkv_elems () Int (* m (+ Q_TP2 KV_TP2)))
(define-fun qkv_bytes () Int (* qkv_elems 2))
(define-fun mhc_begin_f32 () Int (div qkv_elems 2))
(define-fun mhc_begin_bytes () Int (* mhc_begin_f32 4))
(define-fun mhc_bytes () Int (* m MHC_GROUPS MHC_COLS 4))
(define-fun total_with_mhc_bytes () Int (* m (+ Q_TP2 KV_TP2 MHC_U16) 2))
(assert (or
  (not (= (mod qkv_bytes 32) 0))
  (> qkv_bytes RING_SLOT_BYTES)
  (and (<= m 8)
       (or (not (= mhc_begin_bytes qkv_bytes))
           (not (= (mod mhc_begin_bytes 32) 0))
           (not (= (+ mhc_begin_bytes mhc_bytes) total_with_mhc_bytes))
           (> total_with_mhc_bytes RING_SLOT_BYTES)))
))
(check-sat) ; expected: unsat
(pop)

; ---------------------------------------------------------------------------
; 3. Exact equivalence & bounds of norm_projections_tp2_early (`eight_of`, W=2)
;    for every m in 1..=128, row in 0..m, query thread in 0..160, kv thread in 0..64.
; ---------------------------------------------------------------------------
(push)
(declare-const m Int)
(declare-const row Int)
(declare-const tq Int)
(declare-const tk Int)
(assert (and (<= 1 m) (<= m 128)))
(assert (and (<= 0 row) (< row m)))
(assert (and (<= 0 tq) (< tq 160)))
(assert (and (<= 0 tk) (< tk 64)))

(define-fun q_rank () Int (div tq Q_QUADS))
(define-fun q_col () Int (mod tq Q_QUADS))
(define-fun q_at () Int (+ (* row Q_QUADS) q_col))

(define-fun kv_rank () Int (div tk KV_QUADS))
(define-fun kv_col () Int (mod tk KV_QUADS))
(define-fun kv_at () Int (+ (* m Q_QUADS) (* row KV_QUADS) kv_col))

(define-fun slab_quads () Int (* m (+ Q_QUADS KV_QUADS)))
(assert (or
  (< q_rank 0) (>= q_rank 2)
  (< q_at 0) (>= q_at (* m Q_QUADS))
  (not (= (+ (* q_rank Q_QUADS) q_col) tq))
  (< kv_rank 0) (>= kv_rank 2)
  (< kv_at (* m Q_QUADS)) (>= kv_at slab_quads)
  (not (= (+ (* kv_rank KV_QUADS) kv_col) tk))
))
(check-sat) ; expected: unsat
(pop)

; ---------------------------------------------------------------------------
; 4. Bijection of `unpack_qkv_tp2` for every m in 1..=128 and two distinct
;    work items i1 != i2 in 0..224*m (disjoint writes, exact bounds, matches
;    global [m, 160] Q and [m, 64] KV coordinates).
; ---------------------------------------------------------------------------
(push)
(declare-const m Int)
(declare-const i1 Int)
(declare-const i2 Int)
(assert (and (<= 1 m) (<= m 128)))
(define-fun q_part () Int (* m Q_QUADS))
(define-fun kv_part () Int (* m KV_QUADS))
(define-fun total_q () Int (* 2 q_part))
(define-fun total () Int (+ total_q (* 2 kv_part)))
(assert (and (<= 0 i1) (< i1 total)))
(assert (and (<= 0 i2) (< i2 total)))

; Output index for Q items (i < total_q)
(define-fun q_dst ((i Int)) Int
  (let ((rank (div i q_part))
        (rest (mod i q_part)))
    (let ((row (div rest Q_QUADS))
          (col (mod rest Q_QUADS)))
      (+ (* (+ (* row 2) rank) Q_QUADS) col))))

; Output index for KV items (i >= total_q)
(define-fun kv_dst ((i Int)) Int
  (let ((k (- i total_q)))
    (let ((rank (div k kv_part))
          (rest (mod k kv_part)))
      (let ((row (div rest KV_QUADS))
            (col (mod rest KV_QUADS)))
        (+ (* (+ (* row 2) rank) KV_QUADS) col)))))

(assert (or
  ; Out-of-bounds Q write
  (and (< i1 total_q) (or (< (q_dst i1) 0) (>= (q_dst i1) (* 160 m))))
  ; Out-of-bounds KV write
  (and (>= i1 total_q) (or (< (kv_dst i1) 0) (>= (kv_dst i1) (* 64 m))))
  ; Injectivity violation in Q
  (and (not (= i1 i2)) (< i1 total_q) (< i2 total_q) (= (q_dst i1) (q_dst i2)))
  ; Injectivity violation in KV
  (and (not (= i1 i2)) (>= i1 total_q) (>= i2 total_q) (= (kv_dst i1) (kv_dst i2)))
))
(check-sat) ; expected: unsat
(pop)

; ---------------------------------------------------------------------------
; 5. TP2 5+5 mHC split partition: [0..20) U [20..40) = [0..40), 15 group ctrs,
;    exact payload offset bounds inside [0..m*120) floats per rank.
; ---------------------------------------------------------------------------
(push)
(declare-const m Int)
(declare-const rank Int)
(declare-const place Int)
(declare-const eight Int)
(declare-const row Int)
(declare-const col_in_eight Int)
(assert (and (<= 1 m) (<= m 8)))
(assert (and (<= 0 rank) (< rank 2)))
(assert (and (<= 0 place) (< place 20)))
(assert (and (<= 0 eight) (< eight 3)))
(assert (and (<= 0 row) (< row m)))
(assert (and (<= 0 col_in_eight) (< col_in_eight 8)))

(define-fun global_split () Int (+ (* rank 20) place))
(define-fun group () Int (div place 4))
(define-fun global_group () Int (+ (* rank 5) group))
(define-fun ctr_idx () Int (+ (* eight 5) group))
(define-fun col () Int (+ (* eight 8) col_in_eight))
(define-fun part_idx () Int (+ (* (+ (* row 24) col) 20) place))
(define-fun tx_idx () Int (+ (* (+ (* row 5) group) 24) col))
(define-fun rx_idx () Int (+ (* row 120) (* group 24) col))

(assert (or
  (< global_split 0) (>= global_split 40)
  (< global_group 0) (>= global_group 10)
  (not (= (div global_split 4) global_group))
  (< ctr_idx 0) (>= ctr_idx 15)
  (< part_idx 0) (>= part_idx (* 480 m))
  (< tx_idx 0) (>= tx_idx (* 120 m))
  (not (= tx_idx rx_idx))
))
(check-sat) ; expected: unsat
(pop)
