; Arithmetic obligations of the W1/W3 pipeline. Each query seeks a counterexample.
(set-logic QF_LIA)
(declare-const a Int)
(declare-const b Int)
(declare-const p Int)
(declare-const q Int)
(assert (and (>= a 0) (>= b 0) (>= p 0) (>= q 0)))

(push)
(assert (< p 6))
(assert (distinct (< a 16) (< (+ (* a 6) p) 96)))
(check-sat)
(pop)

(push)
(assert (and (< p 6) (< q 6) (= (+ (* a 6) p) (+ (* b 6) q))))
(assert (or (distinct a b) (distinct p q)))
(check-sat)
(pop)

(push)
; Hints cover the whole row tile. The inverse owners are valid.
(assert (< a 96))
(assert (or (>= (div a 6) 16) (>= (mod a 6) 6)
            (distinct a (+ (* (div a 6) 6) (mod a 6)))))
(check-sat)
(pop)

(push)
; Row a, count b, run p, scale offset q.
(assert (and (< a b) (< p 10) (<= (* q 32) (* a 5120)) (< (* a 5120) (* (+ q 1) 32))))
(assert (or (distinct q (* a 160)) (>= (+ q (* p 16) 15) (* b 160))))
(check-sat)
(pop)

(push)
; a = pairs, b = ceiling(pairs/96), p = padded M tiles and q = scheduled task.
(assert (and (<= a (* b 96)) (<= (* (+ b 384) 6) 24575)))
(assert (and (<= (* p 96) (+ a (* 384 95))) (< q (* p 6))))
(assert (>= (+ (* q 2) 1) 49150))
(check-sat)
(pop)
