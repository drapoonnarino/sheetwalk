# From one click to letters: a walkthrough

About 15 minutes on two processor cores, most of it for reading the ink. The numbers below are those of a real run.

## 1. Install

```bash
pip install git+https://github.com/drapoonnarino/sheetwalk
pip install "sheetwalk[ink]" git+https://github.com/DomRusso2/reader-v5
hf download domenicor046/reader-v5 reader-v5.pt --local-dir .
```

`hf` comes with `pip install huggingface_hub`. Python 3.10 or newer.

## 2. Choose a point

Any point on or near a sheet will do, in voxels of the full scan. In VC3D that is what the coordinates of a point show. Here we take x 15118, y 13630, z 7746 in the
2.4 µm scan of PHerc. 841 (volume 20260319124803), a place where the text is known. No point in mind? `sheetwalk survey` picks some.

Best is a place where the sheets run side by side with a little air between them. If the point lies in torn or crowded papyrus, the walk starts at the
nearest clean spot and says how far it moved.

## 3. Grow

```bash
sheetwalk walk --scroll PHerc0841 --volume 20260319124803 --seed 15118 13630 7746 --size 2000 2600 --out page
```

```
turn 200: 1.76 cm2, 98% confirmed, cells per level {0: 28682}, 23 s
turn 400: 4.59 cm2, 98% confirmed, cells per level {0: 76064}, 61 s
{"area_cm2": 4.71, "confirmed": 0.971, "on_prediction": 0.963, "stretch_1_50_99": [0.911, 1.002, 1.233], "met_itself_cm2": 0.0, "seconds": 71, "megabytes": 0}
check on the scan itself: the papyrus runs along the page at 93 % of the spots
```

Only the bricks the page touches are fetched, once. The very first run took 4.6 minutes in all, with compiling and a download of 0.6 GB. A second run is offline.

| What it says | What it means | Worry when |
|---|---|---|
| `confirmed` | share of the page that lies on a band of the surface prediction | below 0.85 |
| `stretch_1_50_99` | distances between neighbours, 1 is right | the first is below 0.8 or the last above 1.4 |
| `met_itself_cm2` | area left out because the page came back to a place where it already was | more than a few percent of the page: something has slipped on the way round |
| papyrus runs along the page | a look at the scan itself, not at the prediction | below 75 % |

Then open `page/papyrus.jpg`. A woven pattern is a sheet. Wood grain or onion rings are a cut through many sheets.

## 4. Check for sheet switches

```bash
sheetwalk check page
```

```
5 new starts reached 76% of the page. There, 94% lies on the sheet they found
```

`page/check.jpg` shows where: green parts were found again, red parts lie on another sheet than most new walks. For a surface made by another tool add its scroll
and volume, and `--cut` to keep only the part around a point that holds together:

```bash
sheetwalk check my_trace.tifxyz --scroll PHerc0826 --volume 20250821151701 --seed 1315 4960 8450 --cut good_part.tifxyz
```

## 5. Read the ink

```bash
sheetwalk read page --v5 reader-v5.pt
```

```
written side up: 0.24 as grown, 0.85 from the other side
wrote page/ink_v5.png (354 s)
```

The reader found that the writing is on the other face, so the surface was turned over, in the files too. `page/ink_v5.png` is the ink map. In PHerc. 841 the letters stand
on their head in our pages: turn the picture by 180 degrees.

Is it writing? Look for rows. Add `--control` to read the layers backwards as well: what looks the same both ways is not ink. A second reader (`--hecate`) helps too.

## 6. Open it in VC3D

`page` is an ordinary tifxyz folder in voxels of the full scan. Put it with the other segments of the volume.

## When it goes wrong

- **The page stays tiny.** The point lies in crushed papyrus, where the prediction has no clear bands. Try a point a few millimetres away.
- **Onion rings in `papyrus.jpg`.** The page has left the sheets. Usually `confirmed` is low as well. Start elsewhere.
- **Letters are cut along a tear.** The two sides may lie on different sheets. Start again on the other side of the tear and compare, or trust only the side of the seed.
- **It takes long.** Time grows with the area: about a minute for 5 cm², nine for 20 cm². Many small pages are safer than a large one.
