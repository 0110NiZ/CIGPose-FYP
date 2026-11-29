# CIM-D: Self + Neighbor + Global

## Experimental Setup

- Training dataset: Fixed 30% COCO subset
- Training epochs: 100
- Batch size: 128
- Precision: FP16 AMP
- Seed: 21
- Head dimension: 256
- CIM: Learnable self, neighbor and global features

## Results

| Metric | Value |
|---|---:|
| AP | 70.1632 |
| AP50 | 90.5213 |
| AP75 | 77.4031 |
| APm | 67.9337 |
| APl | 74.1905 |
| AR | 73.2572 |
| Validation loss | 0.00433578 |
| Best epoch | 100 |
| Reported active training time | 17h 07m 16s |

## Notes

Training completed all 100 epochs.

The reported metrics are taken from validation_results.csv.

D.png uses the historical baseline of 70.2148,
not the later lightweight baseline of 70.3364.

The best model checkpoint and recorded training
configuration are included.

Absolute paths in the original metadata may refer
to the previous E-drive project location.
