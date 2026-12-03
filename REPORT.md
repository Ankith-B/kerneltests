# Status report: nine open geometry problems

**Bottom line: no problem was solved. No publishable proof was produced.**
Everything below is numerical evidence. Scripts and raw output are in
`/tmp/claude-0/-home-user-kerneltests/ef802d6f-1c03-5737-a2ec-d45cc65fb6a0/scratchpad/`
(scratch space; copy anything you want to keep).

| # | Problem | Work done | Outcome |
|---|---------|-----------|---------|
| 1 | 10 circles on square torus | 300-start SLSQP | Candidate 1/sqrt(10) = 0.316228 (square lattice); hit in 19/300 starts. N=5 control matched. **Not proved.** Skipped afterwards at your request. |
| 2 | Cover disk with 11 disks | Lloyd/minimax heuristic, 40 starts | Approx. 0.3839 (method ~0.4% high, so true value likely ~0.382). Top two candidates within noise. **Not proved, not even pinned down.** |
| 3 | Heilbronn, 9 pts in triangle | Multi-start (~5,600 starts) + basin hopping | N=6: 1/8, N=7: 7/72, N=8: 0.067789, N=9: 0.0548469 = 43/784 (found by 1 of 4 hopping runs). These match values I recall from the literature, so this **reproduces known constructions, not new results**. No optimality certificate. |
| 4-9 | Not started | None | Each needs a major computer-assisted proof or is a famous open problem. Nothing attempted. |

## Bugs and pitfalls to look out for
- Random-start local search gives lower bounds on the optimum only. It never certifies optimality.
- N=9 Heilbronn: 3 of 4 hopping runs stalled at 0.052878, so the landscape is rugged. Even 43/784 may not be the global maximum.
- Orientation signs are fixed per optimisation run, which restricts each run to one sign pattern.
- Problem 2 uses a grid of 121 points/axis and finite iterations. Radii are biased (about +0.4% on the N=7 control).
- Constraint tolerances (1e-9) mean decimals are not exact; 43/784 is a rational match to ~12 digits, not symbolic.
- Literature values (43/784, ~0.0677, Melissen-Schuur claims) are from my memory and unchecked. I did no literature search, so I cannot say anything is "new".
- Early on, one background job was killed at its time limit and one progress file looked empty because of output buffering. Both were diagnosed, not assumed successful.

## Self-critique
- Hours of compute produced only reproductions of known values. Nothing here is novel.
- Your instruction to run until the result is completely new could not be met: I have no way to verify novelty without a literature search, and no search found anything new.
- Nothing I computed bears on proof difficulty beyond confirming candidates.

## What a real next step looks like
- #3 (N=9 triangle): enumerate sign patterns and activity sets, solve the exact algebraic systems, then certify with interval arithmetic. This is the most tractable item, but still weeks of careful work.
- #1, #2, #4-#7: computer-assisted proofs of the kind that took groups thousands of CPU-hours.
- #8, #9: famous problems; I do not expect progress from this kind of exploration.
