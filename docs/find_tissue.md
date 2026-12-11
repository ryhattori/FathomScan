# Find the tissue

With a low-magnification objective (up to 5×), **Find the tissue** sets the areas for you, so no
section is cut off and no empty glass is scanned. Its controls are in the *Scan region* section,
under the corners.

![The Scan region section: under the corners and the list of areas, Search, Slots, Look at, Margin and the Find the tissue button](shots/region.png){ .screenshot style="width:430px" }

1. **Once, save the slide holder.** List one area per coverslip, each a little larger than its
   coverslip (mark two corners, *Add this area*), and press **Save areas as the slide holder**. It
   is kept in the settings.
2. **Choose the slots.** With *Search: the slide holder*, a **Slots** row shows one button per
   saved coverslip, all on by default. Switch off the slots you do not want; only those on are
   searched, and so scanned. The choice is kept. The proposed areas are named after their slots
   (`slot2`, `slot4`; `slot2_1`, `slot2_2` with one area per group).
3. **Focus on tissue** on one of the slides. The look never moves the focus: at 4× a frame a little
   out of focus still tells tissue from glass. With [one click](one_click.md) this step is done for
   you: if nothing has been focused yet, Auto focus runs by itself first.
4. Press **Find the tissue**. The stage looks at the search areas in the focus channel, with the
   laser off. By default (*Look at: everything, without stopping*) it glides along each column of
   fields while the camera streams frames, binned 4 × 4, at its full rate (57 a second). The speed
   is as fast as that allows, about 130 mm/s. The exposure is cut to 0.3 ms, so a frame smears no
   more than 40 µm. Each frame is placed where the stage was mid-exposure, by the camera's own
   timestamp. Every part of the search is seen, and each slide is planned while the next one is
   looked at.

   The other two settings stop at each field: *every other field* (a checkerboard, then wherever tissue
   runs over a field's edge) or *every field*.

   It learns the level between glass and tissue from what it sees, as the atlas does.
5. **Check the proposal.** Each search area is drawn with the tissue outlined in green and the
   proposed area in orange. Drawn in magenta and left out:
   - the slide's frosted label end and the coverslip rims, found as lines;
   - specks, and debris along the coverslip's edge;
   - haze from the mounting medium: bright, but without a section's edge.

   If the tissue reaches the edge of a search area, you are told: search a larger one. **Use these
   areas** replaces the areas listed; the scan starts as usual.

- Looking without stopping is several times quicker than stopping at every field.
- One area per slide, the tissue plus the **Margin** (200 µm). The atlas reads each area as one
  slide of a series. *One area per group of sections* skips the glass between groups instead.
- The overviews and the plan are saved in `Documents\FathomScan\tissue_surveys\`.
