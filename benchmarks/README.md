# Where the numbers of the README come from

All scripts read the scans over HTTP and keep what they fetched in a cache (`--cache`). Times are for one processor core.

| Script | What it measures | Takes |
|---|---|---|
| `two_starts.py` | Does a walk that starts 4 mm away find the same sheet? `--without` switches off the step that undoes sheet switches | 25 min |
| `survey_seeds.py` | GrowPatch and sheetwalk from the same seed in 21 scrolls: area, papyrus along the surface, places where a surface meets itself | 2 h |
| `slices.py` | Pictures: one slice of the scan across each scroll with both surfaces | 6 min |
| `pherc0841.py` | Three seeds on known text of the coarser scan of PHerc. 841, distance to the team's surfaces and agreement of the ink maps | 25 min, 2 h with ink |

`survey_seeds.py` and `slices.py` need a clone of [first-letters-survey](https://github.com/Bullo27/first-letters-survey), which holds the GrowPatch surfaces and their seeds.
Run `survey_seeds.py` first.

The other numbers are printed by the commands themselves:

- the page on known text: `sheetwalk walk --scroll PHerc0841 --volume 20260319124803 --seed 15118 13630 7746 --size 2000 2600 --out page`
- the new pages of PHerc. 841: `sheetwalk survey --scroll PHerc0841 --volume 20260319124803 --count 17 --size 2000 2600 --v5 reader-v5.pt --out look`
- the large page and its check: `sheetwalk walk --scroll PHerc0841 --volume 20260319124803 --seed 5826 19266 13122 --size 3800 9000 --at 0.13 0.5 --out large`, then `sheetwalk check large --cut large_trusted`
- the check of a GrowPatch surface: `sheetwalk check first-letters-survey/results/segments/PHerc0826_v3_s9.tifxyz --scroll PHerc0826 --volume 20250821151701 --seed 1315 4960 8450 --starts 8`
- agreement of two readers: `sheetwalk read page --v5 reader-v5.pt --hecate hecate/hecate_9.6um.pth`

`compare_known.py` compares the page on known text with the team's surface and ink map of the same place.
