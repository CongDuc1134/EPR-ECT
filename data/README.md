# Dataset Structure & Access

The raw simulation and measured datasets are not hosted in this repository.

## 1. Dipole Simulation Dataset

- **Total maps:** 33,060 (`32 × 32` points, 5 kHz)
- **Maps per shape:** 6,612 across 5 crack morphologies (`Rectangular`, `Triangular`, `Elliptical`, `Step Rectangular`, `Step Triangular`)
- **Parameter grid:**
  - Width `W`: 12 values in `[0.3, 1.5]` mm
  - Length `L`: 19 values in `[2.0, 20.0]` mm
  - Depth `D`: 29 values in `[0.1, 3.0]` mm
- **Partitions:** 23,148 training maps (labeled subsets of 55, 115, 230, 461, 1,155, or 2,312; remaining maps unlabeled), 6,606 validation maps, and 3,306 test maps.

## 2. Measured Dataset (Al7075 Plate Specimens)

- **Total scans:** 20 archived 5-kHz differential Hall-array scans (`32 × 32` points)
- **Specimens:** 10 surface cracks (2 scans per crack), used in leave-one-crack-out (LOCO) validation:

| Crack ID | Morphology | `W` (mm) | `L` (mm) | `D` (mm) |
|---:|---|---:|---:|---:|
| 1 | Rectangular | 0.7 | 10 | 1 |
| 2 | Rectangular | 0.7 | 10 | 2 |
| 3 | Rectangular | 0.7 | 10 | 3 |
| 4 | Triangular | 0.7 | 10 | 1 |
| 5 | Triangular | 0.7 | 10 | 2 |
| 6 | Triangular | 0.7 | 10 | 3 |
| 7 | Elliptical | 0.7 | 10 | 3 |
| 8 | Elliptical | 0.9 | 10 | 3 |
| 9 | Step Rectangular | 0.5 | 10 | 3 |
| 10 | Step Triangular | 0.5 | 10 | 3 |

## Data Access

To request access or use the datasets, please contact:

**Corresponding author:** Minhhuy Le  
**Email:** huy.leminh@phenikaa-uni.edu.vn
