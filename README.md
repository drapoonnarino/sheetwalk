# sheetwalk

**Click one point in a scroll. Get the sheet it lies on, flat and ready to read.** While the page grows, sheetwalk looks for
*sheet switches*, the places where a surface slips onto the neighbouring sheet, and undoes most of them.

Two processor cores and 4 GB of memory are enough. No GPU, no C++ build, no download of the scan.

![A page of PHerc. 841 grows from one point, parts that slipped onto another sheet are moved back, and letters appear](docs/walk.gif)

*PHerc. 841, 2.4 µm scan: 4.7 cm² from one point, in 71 seconds on one core. Red: links that arrive on another sheet. Orange and blue: the parts
that have to move. This text was already known, so it shows whether the page is right ([see below](#is-it-the-right-sheet-known-text)).*

## What it has shown so far

- **Fewer sheet switches.** Two walks that start 4 mm apart find the same sheet on 92 % of the area they share. Without the step
  described here it is 81 %.
- **Known text comes out.** One point gives the same sheet and the same Greek letters as the team's published surface.
- **New text in PHerc. 841.** One command, left alone for 1.8 hours on one core, chose the places itself and unrolled 17 pages, 50 cm² in all.
  None of them lies on a surface of the open-data bucket. Several carry clear rows of letters.
- **21 scrolls, same seeds as VC3D's GrowPatch.** On equal areas around the seed, the papyrus runs along our surfaces at 83 % of the
  spots and along those of GrowPatch at 62 % (medians). Our pages are smaller, 7.6 against 14.2 cm², because the walk stops where it cannot tell the sheets apart.
- **A check for any surface.** `sheetwalk check` shows where a surface from VC3D or another tool has changed sheets, and cuts out the
  part that holds together.

## Sheet switches

A surface that grows step by step follows its sheet easily until two sheets touch. Then it can slip onto the next one, and nothing
looks wrong afterwards: it lies on a sheet again, only on another. The Vesuvius Challenge lists these *sheet switches* among its
[open problems](https://scrollprize.org/2026_open_problems), and today they are found and corrected by hand.

![Links that disagree with a page, and the parts that have to move](docs/sheets_sorted.jpg)

*Two pages of 2 x 2 cm in PHerc. 841, grown from the black dot without the step described here. Red: links that disagree with the page.
Blue and orange: the parts that lie one sheet too high or too low, darker where it is two. They are 35 % and 31 % of these two pages.*

sheetwalk sees a switch from a distance. From every cell of the page it follows the band of the surface prediction to the place of the
cells one and three steps away. If it arrives one sheet above or below them, the page has switched somewhere between. These links form
long lines (red above) that end somewhere on the page, so it matters on which side one goes around the end. This is the problem of
*phase unwrapping*, known from radar maps, and it can be solved for the whole page at once: every cell gets a whole number, the sheets it
has to move, so that the tears that remain are as short as possible. A series of minimum cuts finds these numbers. The parts are moved,
and the walk goes on from the corrected page. All this happens while the page grows, so a slip does not spread.

**Does it help?** We grew 8 pages of 2 x 2 cm in PHerc. 841, then started again from two other points of each page, 4 mm from the first. If
the walk is right, the new page is the same sheet. This is the share of the common area where both pages lie on one sheet, mean of the 16
pairs ([script](benchmarks/two_starts.py)):

| | all | 2.4 µm scan | 9.4 µm scan | 0–2.5 mm from the start | 2.5–5 mm | 5–7.5 mm | 7.5–10 mm |
|---|---|---|---|---|---|---|---|
| without the step | 81 % | 79 % | 83 % | 86 % | 85 % | 77 % | 79 % |
| **with it** | **92 %** | **94 %** | **87 %** | **92 %** | **97 %** | **92 %** | **88 %** |

**It works on any surface.** `sheetwalk check` takes a tifxyz from VC3D or any other tool, walks again from many points of it and draws where the
new walks lie on it and where they run on another sheet. With `--cut` it saves the part around a point that holds together. The team's spiral
fit works best with [small pieces that are right](https://scrollprize.org/open_problems/winding_annotations), and this is a way to get them: grow
them from one click each, or crop them from a large trace.

![The check of a large page](docs/pherc0841_check.jpg)

*A page of 16 cm² in PHerc. 841, grown in one piece from one point in 12 minutes on one core, and checked with 17 new walks. They reached 81 %
of it. Green: they lie on this page, 77 % of what they reached. Red: most of them run on another sheet. The part around the start that holds together
is 2.9 cm².*

Of the surface that GrowPatch grew in PHerc. 826 (first slice [below](#21-scrolls-the-same-seeds-growpatch-and-sheetwalk)), 8 new walks reached 42 %, and 40 % of that lies on the sheet they found.

## Is it the right sheet? Known text

The page at the top of this README starts from one point on text that the team has published. Nothing of their surface goes into it.

![A slice of the scan with our page and with the team's surface](docs/pherc0841_slice.jpg)

*One slice of the scan across the scroll. Yellow: our page. Blue: the team's surface. Both follow the same sheet around the bend.*

![Our page read by Reader V5, and the team's ink map of the same place](docs/pherc0841_known.jpg)

*The ink on our page and the team's own ink map of the same place, carried onto it. Pale: the two surfaces are more than 0.12 mm apart.*

77 % of the page lies within 0.12 mm of the team's surface. There the two ink maps, made by different readers, correlate at r = 0.85
(0.70 on the whole page), and the letters are the same ([script](benchmarks/compare_known.py)).

On the coarser 9.4 µm scan of the same scroll this is not settled. From the three points of
[Bullo27's test](https://github.com/Bullo27/first-letters-survey/tree/main/analysis/unseen_scroll_pherc0841) our pages end up 39, 18 and 11 voxels from the team's surfaces (medians), and
GrowPatch 28, 20 and 27, so neither counts as being on them. But 94 to 95 % of each of our pages lies on the surface prediction, and only 30 to 34 % of the team's surfaces, which are older than that
prediction. So this test does not tell who follows the sheet ([script](benchmarks/pherc0841.py)).

## 21 scrolls: the same seeds, GrowPatch and sheetwalk

[Bullo27's survey](https://github.com/Bullo27/first-letters-survey) ran VC3D's GrowPatch in 21 scrolls and published seeds and surfaces. We took the
best of its patches in each scroll, by its own measure, and started from the same seed, with the same settings everywhere
([script](benchmarks/survey_seeds.py)).

![Slices of the scan with both surfaces, in four scrolls](docs/slices.jpg)

*Slices of the scan across the scroll at the height of the seed (white dot). Red: GrowPatch. Yellow: sheetwalk. Red lines that cross or double back have
changed sheets. Where the yellow line is broken, sheetwalk has left a tear open. [All 19 scrolls with a page of at least 0.5 cm²](docs/slices_all.jpg).*

| Medians of 21 scrolls | GrowPatch | sheetwalk |
|---|---|---|
| papyrus in the raw scan runs along the surface, equal areas around the seed | 62 % | **83 %** |
| surface lies where another part of it already is | 4.5 % | 0 % (by rule) |
| on the surface prediction | 41 % | 92 % |
| area | 14.2 cm² | 7.6 cm² |
| time | 42.5 min on a 14-core Xeon (as published) | 5.2 min on one core |

The first row is the fair one. It looks only at the scan, not at the prediction we follow, and it compares equal areas: the part of GrowPatch's
surface nearest to the seed, cut to the size of our page. sheetwalk is better there in 17 scrolls and worse in 2 (by more than 2 points; in
PHerc. 268 our page is too small to measure). In the second row GrowPatch goes up to 24 %: no real sheet can be in one place twice.

<details>
<summary>All 21 scrolls</summary>

| Scroll | GrowPatch: area | along the papyrus | meets itself | on the prediction | sheetwalk: area | along the papyrus | on the prediction | minutes |
|---|---|---|---|---|---|---|---|---|
| PHerc. 0125 | 13.7 cm² | 65 % | 0 % | 61 % | 11.6 cm² | 63 % | 93 % | 7.6 |
| PHerc. 0175A | 11.7 cm² | 86 % | 0 % | 63 % | 11.6 cm² | 88 % | 94 % | 6.2 |
| PHerc. 0175B | 14.1 cm² | 61 % | 9 % | 36 % | 2.0 cm² | 82 % | 88 % | 1.4 |
| PHerc. 0191 | 16.2 cm² | 49 % | 6 % | 35 % | 6.4 cm² | 87 % | 92 % | 3.5 |
| PHerc. 0211 | 13.9 cm² | 87 % | 0 % | 65 % | 11.4 cm² | 96 % | 93 % | 2.7 |
| PHerc. 0257 | 16.9 cm² | 13 % | 24 % | 31 % | 0.1 cm² | 53 % | 77 % | 0.4 |
| PHerc. 0268 | 15.7 cm² |  | 24 % | 35 % | 0.0 cm² | 55 % | 60 % | 0.1 |
| PHerc. 0306B | 11.9 cm² | 75 % | 1 % | 49 % | 7.8 cm² | 71 % | 93 % | 5.9 |
| PHerc. 0343 | 12.6 cm² | 69 % | 2 % | 44 % | 6.8 cm² | 86 % | 94 % | 3.3 |
| PHerc. 0358 | 16.0 cm² | 76 % | 4 % | 34 % | 7.6 cm² | 87 % | 88 % | 6.0 |
| PHerc. 0483A | 12.8 cm² | 68 % | 1 % | 47 % | 11.4 cm² | 76 % | 93 % | 8.2 |
| PHerc. 0483B | 13.1 cm² | 50 % | 7 % | 37 % | 6.1 cm² | 70 % | 89 % | 6.4 |
| PHerc. 0490A | 14.2 cm² | 55 % | 17 % | 34 % | 0.7 cm² | 84 % | 90 % | 0.8 |
| PHerc. 0490B | 14.6 cm² | 30 % | 9 % | 30 % | 1.5 cm² | 55 % | 83 % | 1.8 |
| PHerc. 0813 | 13.8 cm² | 90 % | 0 % | 53 % | 11.6 cm² | 89 % | 90 % | 9.4 |
| PHerc. 0826 | 15.0 cm² | 82 % | 3 % | 43 % | 7.7 cm² | 93 % | 93 % | 5.4 |
| PHerc. 0846A | 15.7 cm² | 63 % | 6 % | 40 % | 8.7 cm² | 87 % | 92 % | 5.4 |
| PHerc. 0846B | 15.1 cm² | 60 % | 4 % | 41 % | 4.6 cm² | 78 % | 89 % | 4.3 |
| PHerc. 1203 | 16.1 cm² | 55 % | 5 % | 37 % | 10.6 cm² | 78 % | 93 % | 5.2 |
| PHerc. 1218 | 13.3 cm² | 50 % | 5 % | 41 % | 8.5 cm² | 74 % | 92 % | 6.6 |
| PHerc. 1545 | 15.5 cm² | 58 % | 4 % | 42 % | 5.8 cm² | 86 % | 87 % | 2.5 |

"Along the papyrus": share of spots where the layers in the raw scan run within 20° of the surface, on equal areas around the seed. "Meets itself": share of the surface that lies where
a distant part of it already is. In PHerc. 257 and 268 the seed lies in crushed papyrus: sheetwalk stops at once, GrowPatch goes on across
the layers. In PHerc. 211 the seed lies on the wall of the container, and both surfaces follow it.

![Papyrus on both surfaces in 18 scrolls](docs/growpatch_vs_sheetwalk.jpg)

*Upper picture of each pair: GrowPatch, lower: sheetwalk, same scale. A woven pattern is a sheet, wood grain or onion rings are a cut through many sheets.*

</details>

## New writing in PHerc. 841

`sheetwalk survey` picked 17 places where the sheets run parallel, grew a page of up to 2 x 2.5 cm at each and read it with
[Reader V5](https://github.com/DomRusso2/reader-v5), which has not seen this scroll in training. The pages do not overlap. The three surfaces of
PHerc. 841 in the open-data bucket pass no closer than 0.65 mm, several sheets away.

![Page 01: the papyrus, and the ink on it](docs/pherc0841_new_page.jpg)

*Page 01, one of the 17.*

![The ink on all pages](docs/pherc0841_places.jpg)

*All 17 pages. Rows of letters stand out on 01, 02, 05, 11 and 12, and pieces of rows on 07, 13, 14 and 15. On 10 the author sees what look like letters among the
horizontal streaks, and the two readers agree there at r = 0.64. We would not read 00, 03 and 04: marks everywhere, in horizontal streaks, for reasons we do not know. The surfaces, ready for VC3D, are in [surfaces](surfaces).*

**A second reader.** [Hecate](https://huggingface.co/scrollprize/hecate), the team's own reader, looked at the 1 x 1.4 cm of each page where V5 sees
most ink. On 16 of 17 pages the two maps agree, at r = 0.54 to 0.88, against 0.91 on the known text. On page 06 they do not (r = 0.39). For comparison, one map was moved over the other by 2
to 8 mm, up to 72 times for each page: the best of these reach 0.38.

![Four new pages read by Reader V5 and by Hecate](docs/pherc0841_two_readers.jpg)

*Four of the new pages, read by both.*

**A blind test.** A mark on an ink map is not yet a letter. So the author, who is no papyrologist, looked at 26 pictures without knowing what
they were: ten places of PHerc. 841, the same ten with the layers read backwards, and six places of two scrolls without published text. One
question for each: do you see writing, letters or parts of letters? ([pictures and answers](blind_test))

| | yes | maybe | no |
|---|---|---|---|
| PHerc. 841 | 10 | 0 | 0 |
| the same places, layers read backwards | 3 | 6 | 1 |
| PHerc. 1299 and 1451 | 5 | 1 | 0 |

Chance would give the difference between the first two rows about once in 650 tries (Fisher's exact test, one-sided). The last row is a
warning: ink maps can look like writing where nothing has been confirmed, so we claim no letters in those two scrolls. The pictures came from the
version of the program of the day before. About [one page](blind_test/page.jpg) he wrote (translated from French):

> Letters seem to be written at the top and in the lower middle of the sheet. The pen strokes are long and firmly pressed, which makes me
> think that these really are letters.

## Use it

```bash
pip install git+https://github.com/drapoonnarino/sheetwalk
```

New here? The [walkthrough](docs/walkthrough.md) goes from a click to an ink map in 15 minutes and explains what the numbers mean. The very first run
takes longer, because it compiles the program and fetches the bricks of the scan it needs: 4.6 minutes and 0.6 GB for the page above.

**Grow a surface** from a point (x, y, z in voxels of the full scan, as VC3D shows them):

```bash
sheetwalk walk --scroll PHerc0841 --volume 20260319124803 --seed 15118 13630 7746 --size 2000 2600 --out page
```

This is the page on known text above. The command writes `x.tif`, `y.tif`, `z.tif` and `meta.json` (a tifxyz surface for VC3D), 25 layers of the scan
around it (`layers.npy`) and a picture of the papyrus. `--size` is the largest height and width in voxels of the prediction (9.6 µm here),
`--at` the place of the seed in that window. Your own volumes work too: `--scan` and `--surface` take an OME-Zarr folder or address (uint8, chunks of
64 voxels or a multiple). You can also start from a patch of [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k)
(`--atlas "data/*.parquet" ID`) or go on from any tifxyz (`--start folder`).

**Check a surface**, ours or that of another tool:

```bash
sheetwalk check page
sheetwalk check my_trace.tifxyz --scroll PHerc0826 --volume 20250821151701 --seed 1315 4960 8450 --cut good_part.tifxyz
```

**Read it.** [Reader V5](https://github.com/DomRusso2/reader-v5) also tells which face is the written one, and the surface is
turned to show it. [Hecate](https://huggingface.co/scrollprize/hecate), the team's reader, gives a second opinion:

```bash
pip install "sheetwalk[ink]" git+https://github.com/DomRusso2/reader-v5
hf download domenicor046/reader-v5 reader-v5.pt --local-dir .
hf download scrollprize/hecate hecate.py hecate_9.6um.pth --local-dir hecate
sheetwalk read page --v5 reader-v5.pt --hecate hecate/hecate_9.6um.pth
```

On a processor both run through OpenVINO. V5 takes 3.2 s per tile instead of 7.4 s on our two cores, with the same map
(largest difference 0.009). `--control` also reads the layers backwards. Reader V3, V4 and the team's `ink_9um` run with
`--flat`, given a clone of villa in `VILLA`.

**Take a first look at a scroll.** The program picks places where the sheets run parallel, grows a surface at each,
reads it and lays everything out on one sheet of pictures:

```bash
sheetwalk survey --scroll PHerc0841 --volume 20260319124803 --count 17 --size 2000 2600 --v5 reader-v5.pt --out look
```

It works on every scroll of the open-data bucket that has a published surface prediction. Prefer the 2.4 µm scans: they are
walked on their 9.6 µm level, where that prediction was made, and V5 reads that level best.

## How it works

1. **The map to follow** is the team's published recto prediction (`surface-m7`). It is read in small bricks over HTTP and
   cached on disk, and so is the scan, only where the page lies.
2. **Which way the sheet runs** comes from the prediction itself: the main direction of all sheets within a few voxels.
   In a hole of the prediction, the sheets above and below still give the direction.
3. **Safest first.** A new point needs a clear band of the prediction and confirmed neighbours. Doubtful spots wait until
   nothing safe is left, so they are closed from all sides and never crossed on a thread.
4. **Papyrus does not stretch.** Grid distances stay at 8 voxels, so the page comes out flat without a separate step.
5. **One decision for the whole page** says which sheet each part is on, as described above.
6. **Never twice.** A page cannot be in one place twice. Where it meets itself, the part that came first stays.
7. **Tears stay tears.** Where two parts do not fit, both sides grow up to the tear and a line one cell wide stays open.

[benchmarks](benchmarks) lists where each number in this text comes from. The code is about 2,600 lines of Python with numba. `python -m pytest` tests it offline on a rolled-up sheet made from a
formula, with holes, tears and a part that has slipped onto the next turn.

## Limits

- It follows the published prediction. Where that prediction misses a sheet, the walk stops or can be wrong.
- **Trust a page near its seed.** On the 2.4 µm scan new walks agree with a page on 99 % of the area within 2.5 mm of its start and on 89 % at 7.5 to
  10 mm. On the page of 16 cm² above it was 77 %. So take many pages of a few cm² rather than a large one, and run `check`.
- Across a crack that runs through all sheets, nothing in the prediction says which sheet goes on where. Then the page follows the shortest
  tears, and that can be wrong. Letters cut by a tear are a warning.
- A page that meets itself has gone wrong somewhere on the way round. The second copy is left out, but the mistake before it stays.
  `met_itself_cm2` in `meta.json` tells how much was left out.
- Where a sheet splits into two layers, the program follows one of them. It cannot know which one carries the writing.
- `confirmed` in `meta.json` is the share of points that lie on a band, and `along_scan` a check on the scan itself: the share of spots
  where the papyrus runs along the page. Neither sees a switch to the neighbouring sheet. `check` does. Also look at
  `papyrus.jpg`: a woven pattern means a sheet, onion rings mean a cut through the layers.
- `check` judges with our own walker. Two walks that make the same mistake agree with each other.
- A mark on an ink map is not a letter. Readers also draw marks on blank papyrus. Look for rows, compare with the reversed
  reading, and use a second reader. Even two readers can agree on a crack or a piece of dirt.
- The two readers are not fully independent. Both learned from labels of other scrolls, and some of those may overlap. V5 never
  saw PHerc. 841 in training; Hecate may have seen other parts of it.

## Credits

Scans, surface predictions, meshes, reference ink maps and Hecate: Vesuvius Challenge (open data, CC BY-NC 4.0). Surface
prediction: the `m7` model of the Vesuvius Challenge team. Test design, seeds and GrowPatch surfaces: Bullo27. Reader V4 and
V5: Domenico Russo. ATLAS-15k: Qualzz20. Lossless scan compression: vc-delta3d. The code and this text were written with Claude (Anthropic).

Code: MIT. Surfaces, renders and ink maps in this repository: CC BY-NC 4.0, like the scans they come from.
