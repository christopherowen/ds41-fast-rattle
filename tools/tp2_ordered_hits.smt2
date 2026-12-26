; z3 tools/tp2_ordered_hits.smt2 returns four unsat results.
; One GPU producer. The host completes the previous pass before another starts.
; A pass has at most 40 publications. Acquire/release visibility is a premise.
(set-logic QF_LIA)
(define-fun modulus () Int 4294967296)
(define-fun cursor ((n Int)) Int (mod n modulus))
(define-fun entry ((n Int)) Int (+ 1600 (* 386 (mod (cursor n) 64))))
(declare-const start Int)
(declare-const wrote Int)
(declare-const read Int)
(assert (and (<= 0 start) (< start modulus) (<= 0 read) (<= read wrote) (<= wrote 40)))
(push)
; Unsigned subtraction returns exactly the number of unread entries at wrap.
(assert (distinct (cursor (- (cursor (+ start wrote)) (cursor (+ start read)))) (- wrote read)))
(check-sat)
(pop)
(declare-const i Int)
(declare-const j Int)
(assert (and (<= 0 i) (< i 40)))
(push)
; Each record follows the complete primary and optional early-W13 windows.
(assert (or (< (entry (+ start i)) 1600) (> (+ (entry (+ start i)) 386) 26304)))
(check-sat)
(pop)
(push)
; Two distinct publications in a pass never share any word.
(assert (and (< i j) (< j 40)))
(assert (and (< (entry (+ start i)) (+ (entry (+ start j)) 386))
             (< (entry (+ start j)) (+ (entry (+ start i)) 386))))
(check-sat)
(pop)
(push)
; A host acknowledgement cannot falsely report empty for this pass.
(assert (= (cursor (+ start wrote)) (cursor (+ start read))))
(assert (< read wrote))
(check-sat)
(pop)
