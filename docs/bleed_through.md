# Bleed-through

A fluorophore can show in a channel not meant for it: through a multiband filter, for example,
tdTomato also shows in a green channel (excited a little by the blue light, its light passing the
filter's red band). It shows there as a fixed fraction of its own channel's signal, so *Bleed-through…*
takes that fraction off - here under *Display*, in the scan window's image controls, and in the image
window: choose the channel it shows in (*Take off*), its own channel (*a fraction of*) and the fraction,
or *Measure* - how far the target channel rises with the source's brightest 0.5 % against the tissue at
large (here on the slide where the source is brightest). Only what the source has above the tissue at
large counts as the fluorophore's, so the tissue's own glow is kept in both channels. Measure on a brain
with that fluorophore alone; where a real label shows in both channels in the same cells, type the
fraction measured on such a brain. The rule is kept beside each slide's images (`bleedthrough.json`), so
wherever it is set the scan window, the image window and the atlas window all show the same; here it is
the whole series', and everything sees the corrected channel - the view, measurements, cells, exported
images and the 3D brain. The stitched files are never changed. *No correction* takes it off again.
