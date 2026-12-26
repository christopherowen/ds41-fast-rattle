; A layer owns 97 words. Eight warps publish up to two rows each.
; Expect four unsat results. Visibility and the ordered completion protocol
; are premises, as in tp2_ordered_hits.smt2.
(set-logic QF_LIA)
(define-fun valid ((l Int) (w Int) (round Int) (lane Int)) Bool
  (and (<= 0 l) (< l 40) (<= 0 w) (< w 8) (<= 0 round) (< round 2)
       (<= 0 lane) (< lane 6)))
(define-fun offset ((l Int) (w Int) (round Int) (lane Int)) Int
  (+ (* 97 l) 1 (* 6 (+ w (* 8 round))) lane))
(declare-const l Int)
(declare-const w Int)
(declare-const r Int)
(declare-const x Int)
(assert (valid l w r x))
(define-fun addr () Int (offset l w r x))
(push)
; Every payload word is in range and skips the record's count.
(assert (or (<= addr (* 97 l)) (>= addr (* 97 (+ l 1))) (>= addr 3880)))
(check-sat)
(pop)
(push)
; No two writes in the same pass can alias.
(declare-const k Int)
(declare-const v Int)
(declare-const s Int)
(declare-const y Int)
(assert (valid k v s y))
(assert (= addr (offset k v s y)))
(assert (not (and (= k l) (= v w) (= s r) (= y x))))
(check-sat)
(pop)
(push)
; Every consumed payload word has an executing writer, even for a short row count.
(declare-const m Int)
(declare-const i Int)
(assert (and (<= 1 m) (<= m 16) (<= 0 i) (< i (* m 6))))
(define-fun row () Int (div i 6))
(assert (or (>= row m)
            (not (valid l (mod row 8) (div row 8) (mod i 6)))
            (distinct (offset l (mod row 8) (div row 8) (mod i 6)) (+ (* 97 l) 1 i))))
(check-sat)
(pop)
(push)
; A u16 aggregate cannot overflow even if every prediction were identical.
(declare-const n Int)
(assert (and (<= 0 n) (<= n 96) (>= (* 464 n) 65536)))
(check-sat)
(pop)
