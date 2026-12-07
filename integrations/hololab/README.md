# HoloLab integration

Add this directory as one HoloLab **Pack sources** entry to discover the four
Colmap4D types under `types/` and the Split source under
`algorithms/colmap4d-split/`. Run Split from a registry installation to
materialize the four Type locks. Use the HoloLab client with Type Pack support.
The algorithm needs the published `colmap4d` Python distribution (1.0.4 or
later), NumPy and Pillow in its runtime environment.

Publish the four `types/*` directories with `--publisher-scope col4d`,
then publish `algorithms/colmap4d-split` as an Algorithm to the same
isolated registry. Install `col4d/colmap4d-split@0.2.0` from that registry.
Its input projection accepts the existing timed model layouts. Writing a
full model via its codec preserves the source model bytes, including tracks.
Split's independent component outputs retain their original track-free profile.

The four type definitions and their relative assets are copied from HoloLab's
built-in Colmap4D definitions under Apache-2.0. Copyright (c) 2026 The HoloLab
Authors. The Split source was moved from HoloLab under the same license.
See the Colmap4D repository's [Apache-2.0 license](../../LICENSE).

Keep HoloLab's built-in type definitions in sync while they serve as fallback.
When this source is configured, its four definitions take precedence over the
fallback and each type name has one effective definition. The released Split
0.1.0 remains in HoloLab's history and community registry.
