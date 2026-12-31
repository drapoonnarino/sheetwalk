# Surfaces grown by sheetwalk in PHerc. 841

Scan 20260319124803 (2.4 µm). Each folder is a tifxyz surface in voxels of the full scan: open it in VC3D, or load it with `sheetwalk.surface.load_tifxyz`.
`papyrus.jpg` and `ink_v5.jpg` are half-size pictures of the papyrus and of the ink map by Reader V5. In these two pictures the writing stands on its
head: turn them by 180 degrees to read. `meta.json` holds the seed and the measures.

`00` to `16` come from one command, `sheetwalk survey --scroll PHerc0841 --volume 20260319124803 --count 17 --size 2000 2600 --v5 reader-v5.pt --out look`.
Place 09 had no clear sheet.

| Page | Seed (x, y, z) | Area | On the prediction | Papyrus runs along it | What the ink map shows |
|---|---|---|---|---|---|
| [00](PHerc0841/00) | 9410, 15682, 10562 | 4.6 cm² | 93 % | 77 % | marks everywhere, in horizontal streaks |
| [01](PHerc0841/01) | 14018, 15554, 2626 | 3.8 cm² | 96 % | 88 % | a clear row of letters, blank papyrus above and below |
| [02](PHerc0841/02) | 5826, 19266, 13122 | 3.1 cm² | 94 % | 85 % | clear letters |
| [03](PHerc0841/03) | 15554, 12098, 8130 | 4.6 cm² | 93 % | 83 % | marks everywhere, in horizontal streaks; a row of letters at the top |
| [04](PHerc0841/04) | 7874, 8898, 12738 | 3.9 cm² | 92 % | 81 % | marks everywhere, in horizontal streaks |
| [05](PHerc0841/05) | 9538, 8898, 7746 | 2.9 cm² | 92 % | 91 % | three rows of letters |
| [06](PHerc0841/06) | 17730, 20290, 1218 | 0.9 cm² | 91 % | 90 % | faint marks |
| [07](PHerc0841/07) | 11330, 21442, 13762 | 3.3 cm² | 92 % | 78 % | pieces of two rows |
| [08](PHerc0841/08) | 11842, 20802, 6594 | 2.6 cm² | 88 % | 88 % | faint marks, mostly blank |
| [09](PHerc0841/09) | 5570, 13762, 13890 | 0.8 cm² | 90 % | 83 % | a few strokes, narrow page |
| [10](PHerc0841/10) | 17346, 11970, 834 | 2.7 cm² | 91 % | 91 % | what look like letters to the author, among horizontal streaks |
| [11](PHerc0841/11) | 13506, 9538, 13890 | 2.7 cm² | 90 % | 86 % | rows of letters |
| [12](PHerc0841/12) | 8514, 14914, 2882 | 3.9 cm² | 90 % | 91 % | a clear row of letters and pieces of others |
| [13](PHerc0841/13) | 9794, 6210, 3010 | 3.6 cm² | 91 % | 79 % | pieces of rows |
| [14](PHerc0841/14) | 14146, 9154, 3906 | 3.0 cm² | 93 % | 89 % | strokes and pieces of rows |
| [15](PHerc0841/15) | 12482, 22594, 1090 | 2.0 cm² | 91 % | 77 % | a row of strokes at the top |
| [16](PHerc0841/16) | 17218, 14914, 12866 | 1.8 cm² | 89 % | 81 % | single strokes |
| [known_text](PHerc0841/known_text) | 15118, 13630, 7746 | 4.7 cm² | 96 % | 93 % | the page at the top of the main README: three rows the team has already read |
| [large_page](PHerc0841/large_page) | 5826, 19266, 13122 | 15.6 cm² | 92 % | 85 % | the page of the section on `check`: grown in one piece, trust the part around the seed |

Licence: CC BY-NC 4.0, derived from the Vesuvius Challenge open data.
