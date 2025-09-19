# System Overview

**Data Flow**
1. Input image `I` → `EnergyNet` → energy map `E` (H×W, normalized).
2. `E` → GA optimizer → horizontal seam `S` (length W, 8-connected).
3. Remove seam from image → repeat until target dimension is met.

**Why GA?**
Greedy seam removal can get stuck in local minima—especially with complex textures and long-range dependencies.
The GA performs **population-based global search**, exploring multiple seam families and escaping poor basins.

**Triple Attention**
- Spatial attention emphasizes informative locations.
- Channel attention reweights feature channels (object/edge cues).
- Directional attention encodes gradient orientation and edge continuity.
