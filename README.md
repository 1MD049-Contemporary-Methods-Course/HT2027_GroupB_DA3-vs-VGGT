# DA3 vs VGGT · Group B

## [DA · Depth Anything 3](DA/)

**Created by Hsuan-Chu Chao**

I reconstructed a duck in 3D from a single video and tested nine DA3 configurations. To measure consistency across views, I checked how closely the reconstructed eye, beak tip, and tail tip lined up with their annotated positions in other frames.

### Key findings

- **Higher resolution didn’t always help.** On this clip, GIANT with 10 views at 756 px had the lowest median reprojection error (12.52 px). Increasing the resolution to 1008 px raised the error to 14.69 px.
- **BASE used less GPU memory.** With 10 views at 1008 px, BASE used 45% less peak GPU memory than GIANT at 756 px (5.97 vs. 10.81 GiB), with a higher median error of 16.70 px.
- **DA3’s automatic reference frame selection performed poorly on this clip.** In a separate [20-view test](DA/reference/summary.csv) with BASE at 504 px, DA3 chose frame 16, yielding a median reprojection error of 77.78 px. I tested each frame as the reference and found that frame 05 gave the lowest error (18.52 px).

The group tested VGGT on different scenes, so these results only compare DA3 configurations.

[Full report (PDF)](DA/report/DA3_results.pdf) · [Experiment data](DA/report/experiments.csv) · [Setup and notebooks](DA/README.md)
