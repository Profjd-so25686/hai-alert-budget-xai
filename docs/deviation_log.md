# Deviation log

Every departure from the pre-registered plan is recorded here, on the day it is decided.

|No.|Date|What was planned|What changed|Why|Decided before or after seeing held-out results|Effect on conclusions|
|-|-|-|-|-|-|-|
|1|14 December 2026|Threshold = lowest value at which the budget holds on normal validation windows| Threshold found by lowering it from the top and stopping at the first value that breaks the budget |With alert merging, flagging nearly every normal window merges into a few long alerts, so the literal lowest feasible threshold can be an almost-always-on alarm. Found in unit testing on synthetic scores |Before: no detector tuned, no validation scores computed|Prevents degenerate thresholds. Same result whenever false alerts rise steadily as the threshold falls|



