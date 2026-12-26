# IVORY assets

GNM Body V4 (https://github.com/google/gnm), local upstream checkout 69a73d4e70c0daacdb2af9e71cc8e52260868781, Apache-2.0: left.glb and right.glb are modified exports of the hand and forearm geometry, with four normalized skin weights per vertex and the original joint hierarchy. See licenses/GNM.txt.

Three.js r180 and addons: MIT, see licenses/Three.txt.
fflate: MIT, see licenses/fflate.txt. Bundled version 0.8.2; verified against upstream ESM browser distribution.
IVORY application, procedural skin and synthesized audio are reused from the existing IVORY Performance Studio. No external audio samples are included.
Animation is a visualization, not a validated biomechanical simulation.


## Geometry export method

The existing exporter loads GNM V4 BODY, removes helper joints, uses zero identity and pose, selects the hand and forearm vertex groups, retains triangles wholly inside those groups, and remaps vertex indices. It retains the four largest skinning weights per vertex and renormalizes them. Inverse bind matrices and local joint transforms are exported as glTF 2.0 GLB with little-endian buffers. The bundled files are pinned by SHA256SUMS.txt. The upstream checkout revision identifies the source code, not an independently pinned remote weight artifact; byte-identical regeneration has not yet been demonstrated.

The staging script rejects missing, additional or modified files in this directory.
