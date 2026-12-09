# SpinalCanalAPD

## Overview

This repository is for the "Automatic Estimation of Spinal Canal Diameter" project. It estimates the anteroposterior (AP) diameter of the lumbar dural sac on sagittal T1-weighted MRI and compares the estimates with the measurements of a radiologist.

## Data

- **Images and masks:** sagittal T1-weighted series and their segmentations from the public [SPIDER dataset](https://spider.grand-challenge.org/) (van der Graaf et al., 2024). The canal label (100) is used as the dural sac and the disc labels (201–225) as anatomical context.
- 
- **Annotations:** 156 lines drawn by a radiologist in 3D Slicer at L1–L2, L3–L4 and L5–S1 in 52 randomly selected series, one line per level, each on the slice the radiologist chose. For every line, the file gives the endpoints in voxel and physical coordinates, the length in millimeters, the slice index and the image geometry.
 
Expected layout: 
```
data/
├── images/            # SPIDER T1 images, e.g. 2_t1.mha
├── masks/             # SPIDER masks corresponding to the images
└── annotations.csv    # radiologist measurements
```
