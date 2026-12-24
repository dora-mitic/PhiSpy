# Test plan, written before the detector saw any of the new buildings

**Hypothesis.** The more golden rectangles a building shows, the more people like looking at it.

**Measure.** Golden points of a building: every shape within 5% of φ gets 1, 2, 3, 5 or 8 points for a sequence of 1, 2, 3, 4 or 5 steps.
Settings are those in `phispy_eye.py` (TOLERANCE .05, SIDE .75, GAP .2, CUT .6, crowded 3.6). They were chosen on the first 20 buildings, which are therefore left out of the tests.

**Liking.** *America's Favorite Architecture* (American Institute of Architects and Harris Interactive, 2007): 2,214 people rated photographs, the 150 best liked were published in order.
Buildings are used when one of the two Wikipedia pictures shows a front head-on. This is decided by looking at the photo, before anything is measured.

**Tests.** One-sided, significance level 0.05, corrected for three tests (Holm).

1. Among the ranked buildings, more golden points go with a better rank (Spearman, 100,000 shuffles).
2. Ranked buildings have more golden points than ordinary ones (difference in mean rank, 100,000 shuffles). The ordinary ones are taken evenly through the alphabet from Commons' "Front views of buildings".
3. φ collects more points than other ratios on the ranked buildings. For each building: the share of 60 ratios from 1.1 to 2.6 that φ beats. Null: 50% (Wilcoxon signed-rank).

**Check for a hidden cause.** A building with more shapes has more of every ratio. So 1 and 2 are repeated with golden points as a share of the points an average ratio gets.
