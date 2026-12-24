# Deviation log

Every departure from the pre-registered plan is recorded here, on the day it is decided.

|No.|Date|What was planned|What changed|Why|Decided before or after seeing held-out results|Effect on conclusions|
|-|-|-|-|-|-|-|
|1|14 December 2026|Threshold = lowest value at which the budget holds on normal validation windows| Threshold found by lowering it from the top and stopping at the first value that breaks the budget |With alert merging, flagging nearly every normal window merges into a few long alerts, so the literal lowest feasible threshold can be an almost-always-on alarm. Found in unit testing on synthetic scores |Before: no detector tuned, no validation scores computed|Prevents degenerate thresholds. Same result whenever false alerts rise steadily as the threshold falls|
|2|24 December 2026|Registered plan: ties in event recall broken by validation AUPRC|No change to the registered rule. The settings file, pilot note P10 and code said "ties go to the simpler model", and PCA was selected that way on 14 December. All now follow the registered rule and PCA selection is rerun|Drafting inconsistency between the registered plan and the settings file, found when the code was checked against the plan|After PCA validation results, before any isolation forest or autoencoder result and before any held-out result|The PCA setting is the one the registered rule selects; the earlier selection is kept in the commit history|
|3|24 December 2026|Label runs under 60 seconds apart count as one attack event|No change to the plan. The event code did not yet merge such runs; it now does|Omission found in the same check|Before any held-out result|None expected on validation (25 events, as documented); ensures held-out events are counted as registered|
|4|24 December 2026|Isolation forest and autoencoder run with five seeds; the plan does not say which seed selects the setting|Settings are selected on the primary seed (101). The chosen setting is then fitted with all five seeds, each with its own threshold|Clarification of a point the plan left open|Before any isolation forest or autoencoder result|None expected; the primary seed was already declared for all confirmatory tests|



