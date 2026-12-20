# Grad-CAM: where the model looked

The PDF asks to explain predictions with Grad-CAM on the DSLR photos (Q1(d), Q2(c)). This note
is the idea, our choices, and two lessons from building it.

## The idea

A network turns a photo into feature maps, layer by layer: each map is a grid of numbers (a
"channel") that lights up where some pattern is, such as an edge, a pin row or a chip body.
Grad-CAM (Selvaraju et al., 2017) asks which of those maps a given answer depends on:

1. Pick a layer that still has a spatial grid, and a single number to explain (the "score",
   for example "how much of this region is connector").
2. Run the photo forward, then ask autograd for the gradient of the score with respect to that
   layer's maps: for each channel and position, how much the score would move if that value
   moved.
3. Average each channel's gradient over the grid: that is the channel's weight, how much the
   score cares about that pattern overall.
4. Weight each channel's map by it, add them up, keep the positive part (ReLU) and scale it up to
   the photo. Bright = this area pushed the score up.

It uses activations and gradients only. It is not the transformer's attention: attention
weights say which positions a query read, not what changed the answer, and the PDF warns not to
mix the two up.

## Our choices

- **The layer**: the pixel decoder's output (`mask_projection`), at a quarter of the tile's
  resolution. Every mask is read from it (a dot product with each query's embedding), and at
  that stride a 40 px part is still about 10 cells wide. The last backbone stage (stride 32)
  would blur small parts away.
- **Question 1's score**: the class's semantic evidence (class probability times mask
  probability, summed over the queries, which is how Mask2Former builds its semantic map),
  averaged over where that class is predicted. The class explained is the one with the most
  pixels in the photo.
- **Question 2's score**: for one instance, its query's class logit plus the mean of its mask
  logits over its own mask. "Mask-conditioned": the map explains this instance, not the class
  in general. Five instances per photo, the highest scored.

## Tiles

A DSLR photo is predicted as hundreds of 1024 px tiles, so the map is made tile by tile and
stitched. Two things went wrong first:
- With a score summed over the tile, a tile showing more of the class had a bigger map, and
  the stitched picture showed square seams. Averaging over the class's area fixes the scale.
- Tiles overlap by 256 px; taking the maximum where they overlap still showed edges. Each
  tile's map is now weighted by a ramp that rises from its border across the overlap, and the
  weights are divided out, the way sliding-window predictions are blended.

## Memory: start the graph at the layer

To get a gradient there must be a graph of operations to go back through. The first version
made the input tile "need a gradient", the textbook way to be sure a graph exists. Autograd then
keeps every intermediate result of the whole network for the backward pass: on a CPU, one
1024 px tile held 7 GB, and the run on a full photo was killed for memory.

The gradient we need is only from the score back to the hooked layer. So now the weights are
frozen for the pass (no graph is built before the layer), and the forward hook hands on a copy
of the layer's output that needs a gradient: the graph starts there. The math is the same, and
so are the maps (a test compares them with the textbook version; on a real tile they are
identical to the last bit), but one tile now needs 1.9 GB and a third less time.

## What the maps showed (docs/assignment2.md, section 8.4)

- Connector evidence sits on rows of parallel contacts (memory and expansion slots, edge
  connectors), and also on look-alikes the source boards rarely have: heatsink fins and
  transformer windings. That explains several connector errors.
- On one board the strongest connector evidence is the cloth along the board's edge, where the
  map also paints connector: the failure seen in numbers in the diagnostic.
- Small parts are explained by their own body. Large merged connector instances are explained
  by one real connector while the mask spans far more: the mask's extent comes from stitching.
