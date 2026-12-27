; Run with z3 tools/tp2_w2_pipeline.smt2. All three counterexample queries
; must be unsat. This models scheduling and addressing in split_experts_1152_early,
; not the GPU memory model, the compiler, or floating point arithmetic.
(set-logic QF_LIA)

; At the beginning of an arbitrary pair, the previous step counter was 2*p.
; The two phases use constant indices. A phase writes the other buffer only
; if it has another task. A tail at either test must terminate immediately.
(declare-const p Int)
(declare-const tasks Int)
(assert (and (>= p 0) (>= tasks 1) (<= tasks (* 96 160)) (< (* 2 p) tasks)))
(define-fun step () Int (* 2 p))
(define-fun old_index ((i Int)) Int (mod i 2))
(define-fun old_more ((i Int)) Bool (< (+ i 1) tasks))
(define-fun remaining () Int (- tasks step))
(push)
(assert (not (and
  (= (old_index step) 0)
  (= (- 1 (old_index step)) 1)
  (= (old_more step) (> remaining 1))
  (=> (> remaining 1)
      (and (= (old_index (+ step 1)) 1)
           (= (- 1 (old_index (+ step 1))) 0)
           (= (old_more (+ step 1)) (> remaining 2))))
  (=> (> remaining 2)
      (and (= (old_index (+ step 2)) 0)
           (= (+ step 2) (* 2 (+ p 1))))))))
(check-sat)
(pop)

; A single 96-CTA grid takes task b, then b+96 if present, then 192+ticket.
; Tickets are the distinct prior values returned by atomic fetch_add.
(declare-const src Int)
(declare-const other Int)
(declare-const id Int)
(declare-const alt Int)
(declare-const task Int)
(define-fun assign ((kind Int) (idx Int)) Int (+ (* kind 96) idx))
(define-fun active ((kind Int) (idx Int)) Bool
  (and (<= 0 kind) (<= kind 2) (<= 0 idx) (or (= kind 2) (< idx 96))
       (< (assign kind idx) tasks)))
(define-fun source ((x Int)) Int (ite (< x 96) 0 (ite (< x 192) 1 2)))
(define-fun offset ((x Int)) Int (ite (< x 192) (mod x 96) (- x 192)))
(push)
(assert (and (<= 0 task) (< task tasks)))
(assert (or
  (and (active src id) (active other alt)
       (or (distinct src other) (distinct id alt))
       (= (assign src id) (assign other alt)))
  (not (active (source task) (offset task)))
  (distinct (assign (source task) (offset task)) task)))
(check-sat)
(pop)

; Within one expert group and output row, each of the 160 tiles has four
; warps. Each row uses four lane pairs per warp. Their 2-float stores must
; be in range and pairwise disjoint. The 2560 pairs cover all 5120 columns.
(declare-const a Int)
(declare-const b Int)
(declare-const w Int)
(declare-const v Int)
(declare-const t Int)
(declare-const u Int)
(define-fun valid ((tile Int) (warp Int) (lane Int)) Bool
  (and (<= 0 tile) (< tile 160) (<= 0 warp) (< warp 4) (<= 0 lane) (< lane 4)))
(define-fun col ((tile Int) (warp Int) (lane Int)) Int
  (+ (* 32 tile) (* 8 warp) (* 2 lane)))
(assert (and (valid a w t) (valid b v u) (or (distinct a b) (distinct w v) (distinct t u))))
(assert (or (< (col a w t) 0) (>= (+ (col a w t) 1) 5120)
            (and (<= (col a w t) (+ (col b v u) 1))
                 (<= (col b v u) (+ (col a w t) 1)))))
(check-sat)
