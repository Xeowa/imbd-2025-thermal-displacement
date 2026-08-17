# Results and interpretation

## Competition outcome

The team advanced from the preliminary round to the final of the 2025 National Intelligent Manufacturing Big Data Analysis Competition. The public portfolio intentionally stops at the preliminary-round method because the organizer prohibited public reproduction of final-round data and related material.

Official sources: [competition site](https://imbd2025.thu.edu.tw/) and [finalist announcement](https://imbd2025.thu.edu.tw/news/%E6%B1%BA%E8%B3%BD%E5%90%8D%E5%96%AE%E5%85%AC%E5%91%8A-4/).

## Historical preliminary validation

The submitted report recorded a best validation RMSE of:

```text
1.269709 μm
```

![Historical preliminary-round training loss and validation RMSE](assets/historical-training-curve.png)

This figure is the historical training trace included in the team's preliminary-round submission report. The blue curve is mean training Huber loss computed on standardized targets; the red curve is validation RMSE transformed back to the original displacement scale in μm. Because the quantities have different units and share one vertical axis, the figure should be read as evidence of optimization trends rather than as a direct comparison of their magnitudes.

The reported learning curve decreased from approximately `17.50` at epoch 1 to its minimum near epoch 179 and remained near `1.30` through epoch 200.

## Interpretation boundary

This value is useful evidence that the original optimization converged, but it is not an official hidden-test score. In addition, the original random split operated after overlapping windows were generated, so nearby windows from one source run could cross the split boundary.

For that reason:

- The README labels `1.269709 μm` as historical internal validation.
- The cleaned implementation uses file-level validation.
- No claim of “no overfitting” is made without an independent held-out result.
- Future reproduced metrics should be reported separately rather than replacing the historical record.

## Evidence excluded from GitHub

- Organizer data and submission CSV files
- The 42-page raw answer table
- Test-result spreadsheets containing organizer-derived values
- Final-round data, presentation, and machine output
- Team screenshots containing personal contact information
