; z3 tools/tp2_ordered_hits.smt2 returns seven unsat results.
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
(push)
; tp2-hit-pass-unique, including an arbitrary field within each record.
(declare-const a Int)
(declare-const b Int)
(declare-const x Int)
(declare-const y Int)
(declare-const p Int)
(declare-const q Int)
(assert (and (<= 0 j) (< j 40) (<= 0 x) (< x 64) (<= 0 y) (< y 64)
             (<= 0 p) (< p 386) (<= 0 q) (< q 386)
             (= (+ start i) (+ (* 64 a) x)) (= (+ start j) (+ (* 64 b) y))
             (= (+ (* 386 x) p) (+ (* 386 y) q))))
(assert (or (distinct i j) (distinct p q)))
(check-sat)
(pop)

; An ordered forecast reads the last unacknowledged record. Even at wrap,
; its predecessor address is in the live interval and denotes the last write.
(push)
(assert (distinct (cursor (+ start wrote)) (cursor (+ start read))))
(assert (or (< (- wrote 1) read)
            (distinct (entry (- (cursor (+ start wrote)) 1))
                      (entry (+ start (- wrote 1))))))
(check-sat)
(pop)

; During one forward pass the producer cannot publish an all-hit for
; a pending miss, or move past that miss before demand completes.
; i is the observed hit layer, j is the pending miss, p the forecast.
(push)
(declare-const p Int)
(assert (and (<= 0 p) (< p 40) (< i j) (< j 40)))
(assert (and (>= i p) (= p j)))
(check-sat)
(pop)
