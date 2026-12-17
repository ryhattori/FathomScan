# Brain atlas registration

The **DEPTH** menu measures scans of brain sections by brain region, and puts
the brain back together in 3D. DEPTH stands for *Damage-robust Estimation of Placement in Three-dimensional Histology*. It finds the sections on each slide, places each one in a 3D atlas,
lets you correct every placement by hand, writes region areas, intensities and cell counts per
section, region and hemisphere (and for the whole series), and rebuilds the brain from its sections
in the atlas's space, to explore in coronal, sagittal and horizontal views and in 3D.

![The atlas window: the slides and sections on the left, a section with the atlas's region outlines over it in the middle, and the three steps of the work on the right](shots/atlas.png){ .screenshot }

<a id="mounting-the-sections"></a>

!!! tip "Mounting mouse brain sections for DEPTH"
    ![Mounting the sections: numbered by rows (rows from the top, left to right) or by columns (columns from the left, top to bottom), each section at any angle; what matters is the order they were cut in, rows kept level](figures/mounting.png){ .diagram }

    What matters on the slides is the **order** of the sections, not their angle: a section may lie at any angle, sideways or upside down. The series may start at either end. Section 1 can be the front (anterior, olfactory bulbs) or the back (posterior, cerebellum): with *Numbers run* (under *Options* in step 1) left at *Found from the sections*, DEPTH works out which way the numbers go. If you know, choose *1 is the front (anterior)* or *1 is the back (posterior)*, so that a few misread sections cannot turn the series round.

    DEPTH numbers the sections on a slide in reading order, rows from the top and left to right within a
    row, as the slide appears in its image. Placing uses this order, since by default it lays the series
    on a smooth curve through the section numbers. Mounting the sections in this pattern, in the order
    they were cut, lets DEPTH take the cutting order straight from the slides. Start at the top left of
    the first slide, fill each row from left to right before starting the next, and fill the slides one
    after another. Keep each row level, because a section whose center lies more than half a section's
    height above or below the rest of its row is read as the start of a new row. The pieces of a torn
    section stay together in that section's place.

    Sections mounted in columns (top to bottom, then the next column to the right) are numbered that
    way when *in columns* is chosen under **Then register the brain sections to an atlas** (*Sections
    mounted*), which the scan's own path to the atlas follows, or *by columns* when the slides are
    opened or beside *Reading order* in the window. These are one setting, kept on the computer. Each column is then kept straight in the same way, within half a section's width. Sections
    mounted in any other pattern (back and forth along the rows, for example) can be put in order in the
    list before they are placed. The list is described under [The sections](#the-sections).

## Opening

*DEPTH → Register scans or images…* asks for the slides, several at once: *Add a folder…*
lists every scanned area under a folder (a whole scan's areas in the order they were scanned, or scans
of several days), and *Add images…* takes image files - a slide scanned elsewhere, or sections
photographed - each made a slide of its own (give its pixel size if the file does not say). Files of
one image saved a channel each, such as `slide1_DAPI.tif`, `slide1_GFP.tif` and `slide1_tdTom.tif`, are
listed as one image with those channels, as long as the part of their names that differs names a channel
(a stain, fluorescent protein or dye, a wavelength, or a channel number such as `ch1`) and the files have
the same size and pixel size; a tick box under the list turns this off. Untick
what you do not want and put the rest in the order the sections were cut; folders and files can also
be dropped on the list. Everything you do is saved beside the images, in `atlas_registration.json`,
as you go: open the slides again and you carry on where you left off.

## The window

On the left, the slides and the sections of the one chosen; in the middle, the section
with the atlas over it; on the right, the work in three steps, each with its main button: *1 Place the
sections*, *2 Check each section*, *3 Results*. What is set once or rarely is folded away under
*Options*, *Adjust by hand*, *3D options* and *Measurement options*. Above the section: the channel
shown, the atlas as *Outlines*, *Regions* or *Off*, its *Opacity*, the outlines' color (the colored
button: on screen and in exported images), *Names*, the pixel size drawn and *Landmarks*.

## Straight after a scan

With **Then register the brain sections to an atlas** ticked (under *Acquisition*, or *After
finding: scan them and register to an atlas*), this happens without any clicks. Set *Sections
mounted* under it (*in rows* or *in columns*) to how the sections lie on the slides before the scan,
since the series is placed in that order:

- **During the scan:** each slide is prepared as soon as its stitched images are written, while the
  stage scans the next one. Its sections are found, read by DEPTH, and their images kept in
  `atlas_cache\` beside the slide, by a separate process in the background.
- **When the scan ends:** the atlas window opens on all the scanned slides as one series, in the
  order they were scanned, places them, snaps their outlines to the tissue and rebuilds the brain in
  3D. One progress window stays
  on screen throughout, over each window as it opens, and names each step as it runs: reading the
  sections with DEPTH, lining them up as a series, fitting their pieces, the face-down check, the
  snap and the 3D rebuild. It closes when the brain is shown.

The results are the same as with *Place all sections*. The kept readings only save the time: a slide
whose files change is simply read again.

**For a scan already made**, *DEPTH → Register the last scan (automatic)* does the same in one click:
all the scan's areas open as one series, are placed automatically, and the brain is rebuilt in 3D.
It takes this session's last scan, or asks for a scan's folder. Without the scan-time preparation,
DEPTH reads every section then, which takes a little longer. *Register scans or images…*
also accepts a whole scan's folder, and opens its areas as a series without placing them.

## A series of slides

Sections of one brain usually fill several slides: *Add slides…* adds more
(folders or images, as when opening) and numbers their sections on from the last slide's - with
12 sections on each, slide 2 holds sections 13-24. *Up* and *Down* put the slides in the order they
were cut, and *Remove* leaves one out (its images and its own registration are kept). The series is
saved in `atlas_series.json`, beside the images of the slide it was started from: opening that slide
opens the whole series, and opening another of its slides asks whether to. Everything below - placing,
*Previous* and *Next*, measuring, 3D - works on the whole series.

## The atlas

The default is the Kim lab's unified mouse brain atlas (Chon et al., *Nat. Commun.*
2019) in its second version: 20 µm, with corrected labels, made isotropic. It is the Franklin-Paxinos
labels brought into the Allen CCFv3 space, so its regions carry Paxinos's names (A29a, MPtA, 7N...);
for Allen's names choose the Allen CCFv3 atlas. The Kim labels begin about 1 mm into the olfactory bulb
(875-980 µm), so FathomScan takes the bulb's front from the Allen CCFv3: the same regions everywhere
else, and outlines on the bulb tips that begin a whole-brain series. The Kim atlas's first version is
offered so too, at 10 and 25 µm, and the Allen CCFv3 at 10 and 25 µm; all share the CCFv3 space, so
placements carry over between them. The atlases come from BrainGlobe's atlas
repository, downloaded the first time one is chosen (a few hundred MB at 20 or 25 µm, about 1.4 GB each at
10 µm) into `~\.brainglobe`, where brainglobe-atlasapi finds them too; the ones with the bulb's front are
then made on your computer from two of them. In making them, a piece of cortex labeled inside other tissue
takes the label round it: the Kim labels mark two small islands in the lateral hypothalamus (AP 8 mm)
as Cg2 layer 2/3, which would otherwise count toward Cg2 and draw Cg2 outlines there.

The atlases are their sources', not FathomScan's, and come under their terms, not its GPL. All of them
are in the Allen CCFv3 space and the Kim atlas's reference brain is Allen's. Under the Allen Institute's
Terms of Use, that means free for research and other non-commercial use, with commercial use needing the
Allen Institute's permission. The Kim atlas's second version is CC BY 4.0. FathomScan builds the atlases
with the bulb's front on your PC and never distributes them. In published work, cite the atlas used: Chon
et al., *Nat. Commun.* 10, 5067 (2019), and for the CCFv3 and the bulb's front Wang et al., *Cell* 181,
936–953 (2020), as the Allen Institute's citation policy asks. DEPTH's weights have their own terms
(below).

## The sections

Tissue brighter than the glass is found on the slide, torn pieces of one section
are joined - halves side by side, bulbs under their hemispheres, and a curved flap of cortex or cerebellum
lying beside the section it came off - and strips along an edge are ignored. Two pieces matched as halves that
DEPTH reads as each crossing the midline are two whole sections side by side (two medullas look like a pair of
hemispheres), and are kept apart. The sections are numbered in reading order: rows
from the top, left to right within a row, from the top left corner to the bottom right, or, with *by
columns*, columns from the left, top to bottom within a column. They may lie
at any angle (see *Placing them*); *Turn left / Turn right* turns the slide on screen (the files are
not changed). In the list, untick a section to leave it out (it keeps its number, so the spacing of the others
stays right), drag one to another place, or use *Reading order* and *Reverse*; the choice beside *Reading
order* (*by rows* or *by columns*) numbers this slide's sections that way, and the slides found after it
too. *Draw one…* adds a
section that was missed, or one that was joined to a neighbor (untick the joined one). To group pieces
differently, select sections in the list (Ctrl- or Shift-click): *Join* makes them one section - its two
largest pieces matched as its halves, the rest set in as they lie - and *Split* takes a section apart into the
pieces it was made of. Either discards their placements: place them again. *Find again* finds this
slide's sections afresh; *Find sections again…* under *1 Place the sections* does it on every slide of
the series and then places them (*Find and place*) - use it after an update so that a series registered with an earlier version is found
again with the current one. Both discard placements, landmarks, Joins and Splits.

## The plane they were cut in

*Sections cut* is coronal by default; sagittal and horizontal series
are taken too. For each, the section's axes and tilts are the plane's own, and the slider *Along the
series* moves it along the axis the series runs along (anterior-posterior, left-right, or
dorsal-ventral). Changing the plane keeps every placement where it is, described in the new plane's
terms.

## Placing them

*Place all sections* places every ticked section of every slide, then finds the ones
mounted face down and snaps the outlines to the tissue (each can be turned off under *Options*):

- coronal series, with DEPTH: a network that reads, for every part of a section, where in the atlas it
  lies, and fits the section's place, cutting angle, rotation and size from that. A section may lie at
  any angle, in pieces, torn or with parts missing; pieces that touch are cut apart where the network
  reads two places. Each placement is then nudged so the atlas outline matches the tissue's edge. It
  runs on the computer's processor; its networks come with DEPTH. The series can be kept *in
  section order* (one cutting angle for the series, positions on a smooth curve through the section
  numbers; two hemispheres numbered apart are taken as one section, and a lost section as a gap),
  *in order, evenly spaced* (give the distance between
  consecutive section numbers), or each section placed *on its own*. Set *Numbers run* if you know
  which way: a few misread sections then cannot turn the series round.
- otherwise - for sagittal and horizontal series - by
  searching the atlas's planes for each section: positions along the series, but no tilt or rotation.
  Check every section; sagittal ones are searched in one hemisphere (the two are mirror images, so no
  image can tell them apart).

## Sections to check

With the series kept in order, DEPTH also reads each section on its own. A
section whose own reading lies more than 0.5 mm from the series line is named in the short message
after placing (with those turned over, and any whose face could not be told). It
may have been mounted out of order, be a piece that came off another section, or be misread. It stays
on the line, unless the line contradicts its anatomy (an olfactory bulb that the line puts where the
atlas has little bulb); then it stays where it reads. Either way, on that section *DEPTH's other
reading* switches between the two placements, and back.

## Sections in pieces

DEPTH also reads each piece of a section on its own: a hemisphere or bulb that
came off, turned, face down, or pushed against another, and halves of a section torn apart. Where a
piece reads more than 0.2 mm from where the section's largest piece puts it, every piece is placed by
its own reading: FathomScan sets each one into the section's frame where DEPTH read it (turned, moved,
mirrored if face down against the largest), cutting touching pieces apart first, so the frame shows the
section put back together as it lay in the brain. Such sections are noted "pieces set as DEPTH read
them" (and "touching pieces cut apart") in the list. A section whose pieces read apart but cannot be
set apart is placed by its largest piece ("placed by its largest piece"); check its other pieces by eye.

## Sections out of line

A series is mounted alike and cut from one brain, so a section that reads turned
more than 90° from the sections either side of it, or a whole one set more than 1 mm off the midline they
share, was misread - most often a bulb section, two bulbs side by side reading alike either way up. Such a
section is set from its neighbors' poses instead ("out of line with the series"), unless its own reading
fits the atlas clearly better - by a wider margin for one turned, as two bulbs fit almost alike upside down.
How far off the midline a section lies is judged by its body, not its box: a flap swung out to one side moves
the box. A section that fits the atlas far worse than its neighbors do is tried from their poses too, and
takes one only where it fits better. Every section is kept inside the atlas along the series: none is set in front
of the plane where the atlas's brain is large enough to hold it ("moved inside the atlas's brain").

DEPTH's network is Built with DINOv3: its encoder started from Meta's DINOv3 ConvNeXt-Tiny. Its weights come with DEPTH and are under the DINOv3 License (`DINOv3_LICENSE.md`, beside them), not
FathomScan's GPL. The network was trained in part on Allen Institute sections (in situ
hybridization and connectivity), and its atlas masks are derived from the CCFv3, so the Allen Institute's
terms apply to them as to the atlases.

DEPTH stands each section upright itself. For the search, sections may lie at any angle on the slide too:
with *Find how each section lies (any angle)* ticked, each one is stood upright first. A coronal or horizontal section's mirror axis gives its angle to
about a degree. Each section is then registered onto its neighbors in the series, the way imaging
sessions are registered: the images' local contrast, then a turn and a shift fitted from each
quarter turn. That settles how each one stands relative to the others, and the atlas only has to
say which way up the series stands as a whole. A sagittal section's face is found the same way. One
channel is enough. Untick it if every section is already upright, dorsal side up.

## Snapping the outlines to the tissue

A section shrinks or swells a little when it is cut and
mounted, so even a well-placed atlas sits a little off its edge. *Snap to tissue* (this section) and
*Snap all sections* bend the atlas's outline onto the tissue's edge, its inside following; *Place all
sections* does it for every section as it places them. Each point of the outline moves to a clean edge
(tissue on one side, glass on the other): outward up to 0.6 mm, inward up to 0.2 mm - or up to 0.5 mm
where the outline lies that far out all along a stretch, as over a shrunk brain's surface, not at one
point, as at a tear. A point moving unlike its neighbors is dropped, the outline at the scan's edge is
left alone, and nothing is bent so far that part of the brain is stretched or squeezed more than
twofold. Where the hemispheres lie apart on the slide, each side is bent by itself and the gap between
them stays empty. A piece torn partly off the rest and bent where it lies (a cortex torn from the
midline and from below) is found by its cracks and fitted by itself, the tissue left as it lies; the
cracks stay empty. So is a flap lying apart from the rest in the section's box, or held on by a strand; one
without clean edges of its own to snap to is set by its turn and shift alone where that clearly matches the
image better than leaving it off the brain. A flap joined beside a section as a piece of its own is fitted the
same way, and the glass between a flap and the rest, with any sliver of the atlas the flap was moved off and does not
fill, is left empty. A crack closed at both ends a little under the surface, the cortex beyond it still joined above
and below, is taken as such a tear too. A section is snapped only where it then fits its tissue better; the rest are left
as placed and listed. The snap is landmarks like any others (*Adjust by hand*): move or remove them,
or snap again.

## Correcting them

Every number under *Adjust by hand* can be typed or stepped:

- the position: anterior-posterior, dorsal-ventral and left-right (and *Along the series*);
- the two tilts of the cutting plane and the rotation;
- the width and height, for shrinkage - along the section's own left-right and dorsal-ventral axes,
  whichever way it lies on the slide.

*Tilts and size to every section* copies them across the series, which shares one cutting angle.
Then, with *Landmarks* on (L), drag from a feature of the atlas to where it lies in the tissue: the
atlas bends there and stays put at the section's border. Drag a landmark (a red dot) to move it, and
right-click it to remove it; a landmark where the atlas already fits holds it still while you correct
beside it. *Previous* and *Next* (Page Up / Page Down) step through the sections, from one slide to
the next. *Atlas: Regions* fills the regions in the atlas's colors. Zoomed in, the part on screen is
drawn at full resolution, with the outlines worked out for every pixel and, with *show* ticked beside
*Cells in*, each cell found ringed.

## Naming regions

Hovering names the region under the pointer, its side and its atlas coordinates.
A click picks the region out - outlined in white and named, with its area in this section - and a
click on it again, or outside the brain, lets it go. *Names* writes each region's acronym over it,
where the region is big enough on screen; zoom in for the smaller ones, and hover over a name for the
full one.

## Left and right, and sections face down

Which side is called left is a convention. A coronal
section is taken to be seen from its anterior face, with its right on screen the animal's left. A
sagittal one is seen from the animal's left, the front of the brain on the left; a horizontal one
from below, the front at the top.

A coronal or horizontal section mounted face down looks almost the same, because the brain is nearly
symmetric. DEPTH and the atlas outlines fit it as well as ever, but with its hemispheres swapped.
Its neighbors can tell. With *Find sections mounted face down* ticked, each placed section is
registered onto the sections up to three places along the series, and their left-right differences
are compared. A section whose differences are the mirror image of its neighbors' is turned over.
Real tissue always has some left-right differences: the cut a little tilted, hemispheres not quite
alike, an injection or a mark. A section is turned over only when its neighbors say so well beyond
chance. The rest are left as they are and named, so you can check them by eye.
*Faces judged in* compares the sections in all channels, or in the one that shows something
one-sided best. *Check faces* does the same for sections already placed, and offers to turn the odd
ones over.

What the images cannot tell is which way round the whole series is: if every section were face down,
they would all agree. So the sections are made to agree with each other, the way most of them already
were. If you know which side an injection or a mark is on, check it. If it is on the wrong side,
*Swap left and right* turns every section over at once. *Mounted face down* turns one section over by
hand: the atlas fits it as before, with its sides swapped.

## Measuring

Choose what to measure:

| | |
|---|---|
| *Region areas* | mm² of each region in each section |
| *Intensity* | the mean, median, sum or 95th percentile of any of the channels, over every full-resolution pixel of the region; *labeled %*: the share of the region's tissue labeled in the channel - the channel over a cell body (12 µm) at each pixel, over the section's dimmest tissue, past a threshold taken, in this order, from the cells' signals in that channel where they part in two (with *Cells in* and the channel under *Positive in*: labeled area and positive cells on the same threshold), from the pixels' own two humps, or from the *Positive in* threshold (`<channel>_labelled_from`: cells, pixels or manual). For a reporter expressed in many cells (a cytoplasmic fluorescent protein, for example) this is the reliable measure at 4x, where single cells cannot be told apart. It counts labeled neuropil and fiber tracts too - a reporter that fills the cell fills its axons and dendrites - so a region can be mostly labeled with few labeled cell bodies |
| *Cells in* | the cells of one channel. *Nuclei* (the default): blobs of a nucleus's size (8 µm, adjustable) standing this many times the tissue's own variation at that size above the rest (4x by default), not within a nucleus of the section's edge. *Spots*: every local maximum this many times the pixel noise above its surroundings - it also counts the grain of dim or evenly stained tissue. *Cellpose*: single cells found by Cellpose, where it is installed ([below](#cellpose)). *show* marks what is counted in the section shown. At 4x the nuclei through a section's depth overlap: the count is a density to compare between regions and animals imaged the same way, not every cell, and it falls steadily as the threshold rises |
| *Positive in* | of those cells, the ones positive in other channels - a reporter or marker in a nuclear stain's cells. How it is measured: *Cell body* (the default) - the marker's mean over a cell body (12 µm) round each cell, the glass's level taken off, in units of the section's dimmest tissue (×1 is unlabeled tissue), for markers that fill the cell (mRuby, tdTomato, GCaMP); on its own, every cell in labeled tissue is positive, an unlabeled one among labeled neighbors too. *brighter than surroundings* (on by default where the pixels are 1 µm or finer: 10x, 20x) also asks the cell's body (within 5 µm of the nucleus's center) to be at least as bright as the tissue 9-18 µm round it, so that unlabeled cells among labeled ones are negative. It is not offered at 4x: each 4x pixel holds the whole section's depth, and other cells' bodies above and below fill the surroundings, so the comparison is unreliable - at 4x, *positive* means *in labeled tissue*, and *labeled %* is the measure to use. Even at 20x a widefield cell body differs from its surroundings by about ±10 %, so calls near 1.0 are uncertain: check them with *Review cells...*. *At nucleus* - how far the marker stands above its surroundings within a pixel of the nucleus, in that channel's pixel noise, for a nuclear marker (c-Fos). A cell is positive at this many times that measure. With *from the data* (the default), each section's threshold in each channel is where its cells' signals part in two - the dip between two humps of the histogram under the channels; where they form one hump, there is no positive group to tell apart: the window says so, the threshold beside is used, and the tables say which (`pos_<channel>_separated`). Dragging the line in the histogram sets the threshold by hand. Per region: the number, their share of the cells (%) and per mm²; with several channels ticked, also those positive in all of them. With *show*, positive cells are ringed green, the rest magenta |

and how: the hemispheres separately or together; the finest regions the atlas draws, regions
merged to a level of its ontology, or every structure with its subregions included; and only pixels
with tissue (leaving out tears, empty ventricles and bare glass inside the outline) or everything
inside it. *Measure and export…* writes, into a folder you choose:

| file | contents |
|---|---|
| `atlas_regions.csv` | a row per section and region (and hemisphere): the slide, the section's number in the series and on its slide, the atlas point under its center (CCFv3 µm from the atlas's front, top and right edges, not from bregma), the region's id, acronym and name, and what was chosen; with cells, also cells per mm², and the positive ones (`cells_pos_<channel>`, `pct_pos_<channel>`, `pos_<channel>_per_mm2`), with *labeled %*, `<channel>_labelled` and the threshold it used (`<channel>_labelled_threshold`, `<channel>_labelled_from`); with the threshold each channel's calls used in that section (`pos_<channel>_threshold`) and whether the data set it (`pos_<channel>_separated`: 1 two groups, 0 one group, so the threshold set by hand) |
| `atlas_regions_totals.csv` | each region (and hemisphere) over the whole series: the number of sections it is in, its areas summed, its volume from the spacing between sections (the sum of areas times the spacing), the cells counted (and the positive ones, with their share and density over all), and each channel's mean (weighted by area) and sum |
| `atlas_cells.csv` | every cell counted (*Cells table*): its section, its place on the section and in the atlas (CCFv3 µm), its region and side, and its signal in each *Positive in* channel, its body against its surroundings there (`<channel>_body_vs_surroundings`, with *brighter than surroundings*) and whether it is positive |
| `section_NNN_cell_masks.tif` | with Cellpose's cells and the *Cells table*: each section's masks at the scan's pixels - 0 where there is no cell, else the cell's number in the section |
| `section_NNN_labels.tif` | each section's map of structure ids, 32-bit, 5 µm pixels (*Label maps*) |
| `section_NNN_overlay.png` | each section with the atlas outlines over it, for checking (*Overlays*) |
| `atlas_registration.json` | every section's box, number and placement, the atlas and the measurement settings, with `atlas_registration_quicknii.json` (the placements for QuickNII and VisuAlign); for a series, one per slide and `atlas_series.json` |

The spacing is *Spacing*, or, left at 0, the median distance between consecutive placed sections.

While it measures, a window shows how many sections are done. *Cancel* in it stops the measuring:
the sections under way finish the step they are in, and no tables are written (with Cellpose's
cells, the masks of the sections already done stay in the folder).

## Plots and summary

*Plots and summary…* (in step 3, and under *Atlas* in the 3D tab) shows what was measured as plots and
a summary table, in a *Plots* tab beside the registration. It measures the placed sections as
*Measure and export* does, with the settings under *Measurement options*. If nothing has changed
since the last measuring (by *Measure and export*, by *By a measure* in 3D, or an earlier *Plots and
summary*), those numbers are used again and nothing is measured. While it measures, *Cancel* in the
progress window stops it.

What can be plotted is what was measured: tick *Cells in*, *Positive in*, *labeled %* or the
intensities under *Measurement options* first. With *Left and right hemispheres separately* ticked
there, every plot can show the left and the right apart.

### The controls

On the left of the tab, from the top:

| control | what it does |
|---|---|
| *Plot* | which of the five plots below |
| *Measure* | what the plot shows: positive cells per mm² and their share of the cells, cells per mm², labeled %, mean intensity, then counts, volume, area summed over the sections and summed intensity - each as measured |
| *Hemispheres* | *Left and right apart* (a bar or line each), *Both together*, *Left only* or *Right only*. Measured without *Left and right hemispheres separately*: both together only |
| *Regions* | *As measured (finest)* - the atlas's own regions, a cortical area's layers apart - or a level of the atlas's hierarchy, each region with all its subregions: level 7, for example, gives the isocortex's areas (motor, somatosensory, visual...) |
| *Within* | only the regions inside this one (type a name or an acronym) |
| *How many* | how many regions the ranked plot shows |
| *Smallest area* | regions with less tissue than this over the series are left out: a sliver's density rests on few pixels |
| *Region* | the region whose layers (or parts) are shown |

The toolbar over the plot zooms, pans and goes back to the whole plot. *Measure again* (top right)
measures anew, for example after changing a setting; *Open a table…* plots an `atlas_regions.csv`
written before, from this series or another, with no images needed.

### Regions ranked

![Regions ranked: the isocortex's areas at level 7, labeled % in 568, left and right side by side](shots/plots_top.png){ .screenshot style="width:100%" }

The regions with the highest value, highest first, left and right side by side. The order is that of
both sides together. Here, the labeled % in a red reporter over the isocortex's areas (*Regions*:
level 7, *Within*: Isocortex): the cingulate and infralimbic areas lead, and the frontal association
area differs between the sides.

### Layers of a region

![Layers of a region: the isocortex's layers 1 to 6b, labeled % in 568, left and right](shots/plots_layers.png){ .screenshot style="width:100%" }

A cortical region's layers, from layer 1 to 6b, left and right. For a large region such as
*Isocortex*, each layer is pooled over all its areas (every area's layer 5 together); for one area
(*MOp*, for example) its own layers. A region without layers (the hippocampus, the thalamus) gives
its parts instead.

### Along the series

![Along the series: labeled % in 568 in each section from front to back, for the cortical plate, the striatum and the motor midbrain, left as solid lines and right as dashed](shots/plots_ap.png){ .screenshot style="width:100%" }

The value in each section, from the front of the brain to the back (the section's position in the
atlas, mm from its front), for the regions in the list - each with its subregions. *Add* puts the
region in the box above into the list; *Take out* removes the regions selected in it. The list
starts with the three largest regions. Left and right are a solid and a dashed line. A section
without the region has no point there.

### Left against right

![Left against right: 568-positive cells per mm2, each region's left value against its right, with the line of equality and the regions furthest from it named](shots/plots_lr.png){ .screenshot style="width:100%" }

Each region's left value (x) against its right (y), one circle a region, with the dashed line where
they are equal. The regions furthest from the line are named. Only regions measured on both sides
are shown; it needs *Left and right hemispheres separately* in the measuring.

### Summary table

![Summary table: sections, regions, AP range, section spacing and each measure over the whole series, both sides and each side, then the settings](shots/plots_summary.png){ .screenshot style="width:100%" }

The whole series in one table: the number of sections and regions, the AP range in the atlas, the
spacing between sections, each measure over the whole brain (both sides, left, right), and the
settings it was measured with.

### How the numbers are put together

Each region's numbers over the series are added up as `atlas_regions_totals.csv` adds them: counts,
areas and sums are added; means and labeled shares are weighted by area; densities and the share of
positive cells are taken over the sums (all the positive cells over all the area, not a mean of the
sections' densities). A region at a coarser level holds all its subregions' pixels and cells. Volume
is the area summed times the spacing between sections (*Spacing*, or the median distance between
consecutive placed sections).

### Saving

| button | writes |
|---|---|
| *Save plot…* | the plot as PDF, SVG or PNG (300 dpi), with its numbers as CSV beside it. In PDF and SVG the text stays text, so it can be edited in Illustrator or Inkscape |
| *Save numbers…* | the numbers of the plot (or the table) alone, as CSV |
| *Save every plot…* | every plot, as each is set now, into one folder: PDF, SVG and PNG with its CSV |

## Cellpose

[Cellpose](https://www.cellpose.org) finds single cells with a neural network. Choose it where cells
are resolved (a 10x or 20x objective and finer); with coarse pixels it has little to work on, and
*Nuclei* is the better choice.

Cellpose is a separate program by its own authors and is not installed with FathomScan. Choosing
*Cellpose* in the *Cells in* list shows an *Install Cellpose...* button, which says what will be
fetched and installs it into FathomScan's Python:

- *Cellpose 4* (Cellpose-SAM): one large model for nuclei and cell bodies. It needs an NVIDIA GPU to
  be practical.
- *Cellpose 3*: its nuclei and cell-body models. Lighter, and usable without a GPU, at minutes a
  section.

A Cellpose already installed in FathomScan's Python is used as it is. Its models are downloaded from
its authors' servers the first time it runs. See Cellpose's own site for its license and the terms of
its models.

With Cellpose chosen, the list beside it sets what to find - *nuclei* (a nuclear stain) or *cell
bodies* (a marker that fills the cell) - and the size is their typical diameter. What Cellpose finds
in a section is kept, so it is run once for each section and setting. *Positive in*, the thresholds,
the tables and the 3D view work on Cellpose's cells as on the built-in ones.

Cellpose gives each cell's mask, not only its position, and FathomScan keeps it:

- With *show* ticked and the view zoomed in, each cell is drawn by its outline.
- *Cell mask* is offered in the *Positive in* list of measures: the marker's mean inside each cell's
  own mask, in *Cell body*'s units, and with *brighter than surroundings* as there. With masks of nuclei and a
  marker that stays out of the nucleus, *Cell body* is the better choice.
- The cells table has each cell's area, and each section's masks are saved with it
  (`section_NNN_cell_masks.tif`).

## Pictures

*Export images…* saves each placed section (or the one shown) with the atlas over it as
on screen - outlines or regions, at the opacity and in the outlines' color set above the section - at
1 to 20 µm a pixel, as PNG or TIFF (the pixel size written in), with the section's number and position
on it if you like - the channels displayed merged in their colors (as shown), or the *Show* channel alone
in gray.

## More

- [Bleed-through](bleed_through.md): a fluorophore that shows in a channel not meant for it.
- [The brain in 3D](brain_3d.md): the brain rebuilt from its sections.
