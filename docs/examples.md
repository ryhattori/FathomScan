# Example images

All from one scan of a whole slide of twelve mouse brain sections: 168 fields over 50 × 25 mm,
3 channels, 4x objective, *2x2 binning* (1.69 µm per pixel), at the default settings. The pictures are turned a quarter for display; the files keep the
stage's orientation.

**The whole slide**, merged in the application's colors:

![The whole stitched slide, three channels merged](examples/slide.jpg){ .screenshot }

**One section, and a patch of it at the saved resolution**, every pixel as written to disk:

![One section, and the boxed patch at full resolution](examples/zoom.jpg){ .screenshot }

**The same section in each channel**, and merged:

![The section at 385, 473 and 568 nm, and merged](examples/channels.jpg){ .screenshot }

**Where the fields meet.** Each dashed rectangle is one camera field; the seams inside them are
invisible because neighbors are registered and blended across their overlap:

![The section with the camera fields outlined](examples/fields.jpg){ .screenshot style="width:600px" }
