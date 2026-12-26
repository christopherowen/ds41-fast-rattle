; Startup credits use only a slot in the already agreed permutation.
; Arithmetic model of OffloadState::seed_boot_support. Four unsat checks.
(set-logic QF_NIA)
(declare-const cap Int)
(declare-const slot Int)
(assert (and (> cap 0) (<= cap 384) (<= 0 slot) (< slot cap)))
(define-fun product ((s Int)) Int (* 16 (- 384 s) (- 384 s)))
(define-fun credit ((s Int)) Int (div (product s) 147456))
(push)
; Product also fits on 32-bit hosts. Even a use in each of the initial
; 128 runs cannot overflow u8. Subsequent epochs use tp2_decode_support.
(assert (or (> (product slot) 4294967295) (< (credit slot) 0)
            (> (credit slot) 16) (>= (+ (credit slot) 128) 256)))
(check-sat)
(pop)
(push)
; A later slot cannot receive a larger initial keep score.
(declare-const later Int)
(assert (and (> later slot) (< later cap) (> (credit later) (credit slot))))
(check-sat)
(pop)
(push)
; With identical loaded prefixes, arbitrary rank-local order in discarded
; slots has no effect on the seeded count of a given expert.
(declare-const a Int)
(declare-const b Int)
(assert (and (<= 0 a) (< a 384) (<= 0 b) (< b 384)))
(assert (or (= a b) (and (>= a cap) (>= b cap))))
(assert (distinct (ite (< a cap) (credit a) 0) (ite (< b cap) (credit b) 0)))
(check-sat)
(pop)
; The prior disappears after five halvings without any further observations.
(assert (distinct (div (credit slot) 32) 0))
(check-sat)
