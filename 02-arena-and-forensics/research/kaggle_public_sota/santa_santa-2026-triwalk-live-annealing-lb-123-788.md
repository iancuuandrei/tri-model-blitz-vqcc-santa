# Santa 2026 | Triwalk Live Annealing

**123,788 instructions across all 1,000 puzzles** · 123.79 instructions per puzzle on average.

### The Elf Calculator challenge

In [Santa 2026](https://www.kaggle.com/competitions/santa-2026), each puzzle starts with a set of positive integers in registers. A valid arithmetic program must produce every target value at some point during execution, using addition, subtraction, multiplication and exact integer division within the puzzle’s register and value limits. The objective is to minimize the total instruction count across all 1,000 puzzles.

This notebook contains the complete saved programs, a replay checker and a ready-to-use submission file. Run all cells to reproduce the score, or download `submission.csv` from the **Output** tab.

The comparison below reports independently verified public solutions. Lower instruction counts are better.

## Check the programs

Every saved program is replayed against the official puzzles. The checker validates register indices, initialized operands, exact division, value bounds and target coverage. It also verifies the total instruction count across all 1,000 puzzles.

## Program lengths

The histogram shows how instruction counts vary across puzzles, with the median highlighted. The table lists the eight longest programs, so readers can quickly explore the cases that contribute most to the total score.

## Get the file

Once the replay checks pass, the notebook writes `submission.csv` to **Output**. The file contains one row per official puzzle, with its ID and complete arithmetic program. It is ready to submit to the competition. `LICENSE.txt` accompanies the programs.

## Acknowledgments

This portfolio builds on the Santa community’s publicly shared solutions, including [Open Frontier (ozertuu)](https://www.kaggle.com/datasets/ozertuu/santa-2026-sota-portfolio-programs), [Ishan Karnick](https://www.kaggle.com/datasets/ishankarnick/santa-2026-frontier-programs), [GoodPJW](https://www.kaggle.com/datasets/goodpjw2008/santa-2026-dag-lns-programs) and [fleongg](https://www.kaggle.com/datasets/fleongg/santa-2026-slow-cooling-engine-and-programs). Thanks to all contributors who have made their work available. The accompanying `LICENSE.txt` in **Output** retains the source credits and license notices.