; z3 tools/tp2_strip_reset.smt2 returns five unsat results.
; One 32-lane reset before both ordered subsets. Each subset has at most
; 16 * 6 groups and exactly four arrivals per active tile. Kernel ordering,
; warp barriers and device-scope release/acquire visibility are premises.
(set-logic QF_LIA)
(declare-const g Int)
(declare-const subset Int)
(declare-const t Int)
(assert (and (<= 0 g) (< g 96) (<= 0 t) (< t 36) (<= 0 subset) (< subset 2)))
(define-fun off () Int (* subset 96))
(define-fun ready () Int (+ off g))
(define-fun base () Int (- 3648 off (* 96 36)))
(define-fun strip () Int (+ off base (* g 36) t))
(push)
; Exactly one clearing lane and iteration exist for every ready word.
(assert (or (< ready 0) (>= ready 192) (>= (div ready 32) 6)
            (distinct ready (+ (mod ready 32) (* 32 (div ready 32))))))
(check-sat)
(pop)
(push)
; Both subsets use an identical in-bounds tile location outside the prefix.
(assert (or (< (- 3648 off) 3552) (< strip 192) (>= strip 3648)
            (distinct strip (+ 192 (* g 36) t))))
(check-sat)
(pop)
(declare-const other Int)
(assert (and (<= 0 other) (< other 96)))
(push)
; Hot and cold readiness never alias, even for arbitrary unequal groups.
(assert (= g (+ 96 other)))
(check-sat)
(pop)
(push)
; A different group cannot publish through this tile's counter.
(assert (and (distinct g other) (<= (+ 192 (* 36 other)) strip)
             (< strip (+ 192 (* 36 other) 36))))
(check-sat)
(pop)
(declare-const old Int)
(declare-const i Int)
(assert (and (<= 0 old) (< old 4294967296) (= (mod old 4) 0) (<= 0 i) (< i 4)))
(push)
; Only arrival four publishes ready, and wrapping the counter preserves
; the inductive invariant for the next subset, layer or graph replay.
(assert (or (distinct (= i 3) (= 3 (mod (mod (+ old i) 4294967296) 4)))
            (distinct 0 (mod (mod (+ old 4) 4294967296) 4))))
(check-sat)
(pop)
