# Troubleshooting

## The camera does not connect

Another program has it: close SpinView (or a second FathomScan),
then press *Connect camera*. Spinnaker gives a camera to one program at a time.

## The stage does not connect

Check that Zaber Launcher is installed, that the serial port is
right, and that every device in the chain has power: a device without power can make the whole
chain look dead.

## The stage refuses to move

An axis that has lost its reference will not accept moves. Press
*Home XY* (or tick *Home axes if unreferenced* and reconnect), after clearing the stage.

## Features are doubled at the seams

The camera has turned in its mount, or the field of view is
wrong. Check the mount, then *Square camera*, then *Check geometry* on a scan.

## Bands or brightness steps at the seams

The illumination reference is missing or stale for
this objective: take a dark reference, then *Measure on a uniform slide* (or, without one,
*Measure illumination*).

## The first fields are out of focus

Press *Auto focus* on tissue before starting, and again
after changing objective, slide or coverslip.

## Some fields are soft

A sweep whose peak landed at its edge is noted in the scan's records
(*peak at the edge of the sweep - consider a wider span*); a wider *Sweep* fixes it. Choose a
bright, structured *Focus channel*.

Fields soft or doubled **along the direction the stage moves**, while focus is right, mean the stage
was still ringing when the frame was taken: raise *Extra settle* (under *Focus*) in steps of 25 ms.
See *Extra settle* under [During a scan](focus.md#during-a-scan).

## The image is saturated

The readout reports the percentage of clipped pixels, and the live
image shows them red; press **Auto exposure**, or lower that channel's exposure or power until it
reads zero on the brightest tissue. A binned scan (*2x2 binning*) puts about four times the light in each pixel of an
unbinned one, so judge the exposure in the live view at the scan's binning, which it uses.

## 385 nm seems to be off

It is invisible to the eye. Check the camera image.

## The window is too small

The panel scrolls, the strip above the image wraps onto a second
row, and *View → Collapse all* folds everything you are not using.
