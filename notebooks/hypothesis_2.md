# Second plan: a repeated pattern counts once

Written on 24 December 2026, after the first test (`hypothesis.md`) had failed and before any building was measured with the new rule in the tests.

**Why.** The first count mostly counted windows. A row of equal windows is symmetry and rhythm. The golden ratio is about recursion: a shape that holds a smaller copy of itself.

**New rule.** Golden rectangles of the same size (within 10%) count once when they stand at the same height or exactly above each other (middles within 20% of their size). The same shape at another height *and* another width counts again. Points for a sequence stay 1, 2, 3, 5 and 8. Every other ratio is counted by the same rule. The two settings were chosen by looking at the first 20 buildings, which are not in the tests.

**Tests.** The same three as before, one-sided, significance level 0.05, Holm.

**What the results may be used for.** The idea came after seeing the results for the 57 test buildings. So on those buildings the new rule is only a **first look**. It can be confirmed only on **new buildings**, with this rule unchanged.
