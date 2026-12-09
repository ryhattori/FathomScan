# Binning

![Full resolution, and 2x2 binning at a quarter of the exposure or raised again: pixel size, speed and signal to noise for each](figures/image_modes.png){ .diagram }

**Binning**, at the top of the window beside the objective, decides what the saved images are. It
is a scientific choice rather than a default worth guessing. It changes the images a scan writes,
and the live view, which is binned the same way so that it shows what a scan will record: 2 × 2
binning puts about four times the light in each pixel, so a channel can look fine unbinned and
clip in a binned scan at the same exposure.

2 × 2 binning adds four sensor wells into one pixel. Signal rises 4× against 2× the shot noise,
so a quarter of the exposure gives the **same** noise per binned pixel. With a quarter as many
pixels, readout is shorter too, whatever the exposure.

Switching to *2x2 binning* quarters the exposure column, so the picture stays as bright and the noise
the same, in less time. Switching back multiplies the column by four, exactly. The channel
table always shows the exposure the scan uses. To spend the binning on noise instead of time, raise
an exposure in the live view until just short of red pixels.

| choice | pixel, 4x objective | time | noise |
|---|---|---|---|
| **Full resolution**: no binning | 0.85 µm | baseline | baseline |
| **2x2 binning**, as switched (¼ exposure) | 1.69 µm | about half | the same |
| **2x2 binning**, exposure raised 4× again | 1.69 µm | a little less | half |

The cost of binning is real: detail finer than two pixels is gone. Choose *Full resolution* when
sub-micron structure matters.
