# Focus

![The laser locks on the top of the coverslip; the image sweep finds the tissue 40-90 um below it; the laser modes seed, every and off](figures/focus.png){ .diagram }

!!! success "The headline method: adaptive focus on the image"
    The method the FathomScan manuscript describes and tests is the **adaptive focus during a scan**
    ([During a scan](#during-a-scan)): each field's focus is predicted from its scanned neighbors and
    checked on the image, with a full sweep (*learn*), a short confirming sweep (*verify*) or none
    (*trust*), as the recent errors allow. It is what a scan does with the window's defaults:
    *Refine focus on the image* and *Adaptive* ticked, and *Focus* at
    *Laser AF: first fields and recovery*. The laser autofocus only seeds the first fields and
    rescues a scan that has lost the plane, and the method works without it.

    The other settings on this page (the laser at every field, *Refine focus on the image* or
    *Adaptive* off) are the conventional ways of focusing, kept for comparison and special cases.
    The **Auto focus** button is a set-up step before a scan, not the scan's focusing.

FathomScan has two ways of finding focus, and they answer different questions.

**The laser (Zaber HL04) finds the glass.** Per
[Zaber's own description](https://www.zaber.com/articles/autofocus) it measures "the position of
the first air-glass interface" — the top of the coverslip — and holds a fixed offset from it. It
is fast, works on an empty field, and does not care what the specimen looks like. What it cannot
do is find the specimen: the tissue sits tens of micrometers below the coverslip (typically 40–90 µm), and that gap changes with the slide, the mountant and the coverslip.

**The image sweep finds the specimen.** It steps the focus through the tissue, measures sharpness
on the actual image, and takes the peak. It is the only mechanism that looks at what you want in
focus — at the cost of a few exposures.

## Auto focus

The **Auto focus** button does the whole sequence in one press:

1. the laser finds the coverslip from wherever focus happens to be, moving into its tracking band
   and hunting across it if it cannot see the glass from there;
2. a wide sweep brackets the specimen underneath;
3. a short sweep settles on the sharpest plane;
4. that plane becomes the autofocus reference, so every later field lands on the specimen rather
   than on the glass.

The reference is stored only when step 3 genuinely found a peak: pressing it on an empty field
leaves the previous one alone rather than poisoning it. Press it again after changing objective,
slide or coverslip.

## Changing objective

Swap the lens, then choose it in the **Objective** bar at the top of the window: everything that
belongs to an objective follows (see [The objective bar](main_window.md#the-objective-bar)). The first time an
objective is used:

1. Choose it in the bar.
2. Focus on the specimen **by hand** (PgUp / PgDn, or Z ▲ / Z ▼).
3. Press **Set closest focus here** in the bar. Above 5×, Auto focus, focus sweeps, the laser's
   focus, the illumination measurements and scans are refused with that objective until it has
   a closest focus: a 10× has about 4 mm of working distance and a 20× about 1 mm, and the
   laser's search for the glass can travel millimeters.
4. If the lens can reach the slide holder's raised edges, press **Reach limits...** and set where
   the stage may go with it (*Here* takes the stage's position). Moves past them are refused,
   jogs stop at them, a scan with a field outside them is refused, and homing X/Y is refused
   while any is set.
5. Calibrate what the bar says it still needs: *Check geometry* and *Square camera* on a first
   scan, *Measure illumination* or *Measure on a uniform slide*.

Objectives are rarely parfocal: the tissue is in focus at a different height with each. So what
FathomScan remembers about focus is kept **per
objective**, like the calibrations:
- the heights the image confirmed;
- the distance from the laser lock to the tissue in recent scans;
- Auto focus's remembered lock offset.

After a change it proposes only the new objective's own. Until it has some, it starts from the laser
lock or from wherever the focus is.

**Closest focus** (in the bar at the top, and in *Calibration → Field of view*) is the nearest the
focus may come to the slide with that objective. No move, focus sweep, autofocus hunt, jog or laser tracking band goes past it. Focus
on the specimen with the objective and press **Here + 300 um**. It is kept per objective; leave it at
*no limit* for objectives with a long working distance (the 4× cannot reach the glass within the
focus travel), and set it for the 10× and 20×.

## During a scan

![Refine focus on the image: sweep, steps, focus exposure, focus channel, adaptive, trust tolerance](shots/focus.png){ .screenshot style="width:507px" }

This is FathomScan's headline method. Each field's focus is **predicted from its scanned neighbors** — a section is flat to a few
micrometers over a field or two — and then checked on the image, with as little sweeping as the
evidence allows:

| tier | when | what it costs |
|---|---|---|
| **learn** | nothing known nearby | a full sweep |
| **verify** | neighbors known | jump to the prediction, then a short confirming sweep |
| **trust** | the last few checks matched | go straight to the prediction; re-check every few fields |

Any surprise — a check that misses by more than the **trust tolerance**, or a peak at the edge of
its sweep — drops it back a tier. A field that finds its own peak is measured rather than
inherited, so errors do not build up along the scan.

The settings, under *Refine focus on the image*: **Sweep** (the range covered, 120 µm by
default), **Steps** (planes per full sweep, 9 by default: 15 µm apart; a confirming sweep takes 3–5 planes at the same spacing), **Focus exposure**, **Focus channel** (the wavelength
focused on; a bright, structured one is best), **Adaptive** (the tiers above) and **Trust
tolerance**. The focus exposure only has to show structure, not make a good picture: a short
one often focuses more reliably than a long one that saturates a bright channel when binned.

**Above 5× the sampling follows the objective** (the one chosen in the bar at the top). The depth of field at
10×/0.45 is about ±2 µm against ±10 µm at 4×, so the scan samples finer inside the same sweep: at
10× the confirming sweep steps 4 µm instead of 15 (up to seven extra planes, about the same
±30 µm reach) and accepts a flatter peak (its planes sit closer together on the curve), every field is
confirmed - none is trusted on the prediction alone, which misses by more than the depth of field
there - a full sweep takes planes 10 µm apart, and the test for an empty field looks at 2 × 2-
averaged frames (nuclei are ~12 pixels across there, too wide for a pixel-by-pixel test). The
sweep's range is never changed. At 5× and below everything is exactly as set. The log says which sampling a scan used.

**When the laser is used** is the *Focus* setting, just under the output options:

| setting | the laser is used |
|---|---|
| **Laser AF: first fields and recovery** (the default; the headline method) | only to seed the scan when image sweeps at the first field and then the grid's middle field both find nothing to focus on, and to rescue a scan that has lost the plane |
| **Laser AF: every field** | before every field: the conventional arrangement, slower, and the only choice with *Refine focus on the image* off |
| **Laser AF: off** | not at all; focus comes from the image alone |

The default is not an economy measure. Predicting a field's height from its neighbors is closer
than predicting it as "this field's laser lock plus the neighbors' offset from theirs": routing
the prediction through the coverslip adds noise, because the glass-to-tissue gap is exactly what
varies.

**Extra settle**, just under *Focus*, is a pause at every field before its first frame. FathomScan
waits until the stage is on the field's position and then a fixed 50 ms for the image to stop
ringing; *Extra settle* (25 ms by default) is added to that. The default suits the stage FathomScan
was developed on. If fields come out soft or doubled along the direction the stage moves, the
stage is still ringing: raise *Extra settle* in steps of 25 ms until they are sharp. Lowering it
saves a little time per field, but never takes the wait below the fixed 50 ms.

**Without an HL04**, FathomScan says so once in the log and focuses from the image for the whole
run: no errors, no failed fields. A scan that drifts out of range recovers more slowly without
the laser, and *Auto focus* reports that no autofocus is connected.
