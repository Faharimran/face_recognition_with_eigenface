# Moving from the synthetic exercise to team data

The temporary PCA and matching code lives in `demo_models.py`. It allows Student 3 to work independently. The team interfaces have not been tested because no teammate code or photographs were supplied.

## What to request

| From | Input needed | Why |
| --- | --- | --- |
| Student 1 | Image rows, aligned ID labels, dimensions, preprocessing, split indices and stable sample IDs | Keep each image paired with the right label and avoid duplicates across sets |
| Student 1 | A nearest-neighbor prediction function for pixels and coordinates, with a stated tie rule | Use exactly the same classifier in both comparisons |
| Student 2 | A training-only PCA fit and a function that projects new rows with the saved mean and basis | Avoid learning anything from validation or held-out rows |
| Both | Agreed split protocol, admissible k values and gallery sizes | Keep all comparisons fair and feasible |

## Array conventions

Use n for training count, q for query count, d for pixels per image, and k for retained directions. The synthetic example has d = 24 × 20 = 480.

| Name | Shape | Meaning |
| --- | --- | --- |
| X_train, y_train | (n, d), (n,) | Training images and person IDs |
| X_query, y_query | (q, d), (q,) | Query images and their labels, kept separate until scoring |
| image_shape | (height, width) | Row-major flattening, grayscale intensities scaled to [0, 1] |
| mean | (d,) | One training average per pixel |
| basis | (d, max_k) | Orthonormal eigenfaces in columns in the demo |
| gallery, queries | (n, k), (q, k) | Coordinates from the same mean and basis |
| guesses | (q,) | One predicted ID for each query in original order |

A label vector with shape (q, 1) can accidentally compare every guess to every label. The accuracy function rejects this shape. If Student 1 returns a column, check it has exactly one column, then select that column with `labels[:, 0]`. Keep the ID type consistent.

For grayscale bytes, convert to floating point and divide by 255 once. If rows are already normalized, leave them unchanged. Scaling by the known constant 255 requires no fitted statistics. Estimate any learned preprocessing on training data alone.

## Row-oriented and column-oriented image matrices

Phase 1 uses **one image per row**. A teammate may store **one image per column**. Both layouts can hold exactly the same images. Agree on which axis identifies an image before indexing, centering or projecting.

| Operation | Row-oriented | Column-oriented |
| --- | --- | --- |
| Store n images with d pixels each | `X_rows.shape == (n, d)` | `X_cols.shape == (d, n)` |
| Store 160 synthetic training images | `(160, 480)` | `(480, 160)` |
| Get image i for label `y[i]` | `X_rows[i, :]` | `X_cols[:, i]` |
| Compute the training mean with a singleton dimension | `X_rows.mean(axis=0, keepdims=True)` gives `(1, d)` | `X_cols.mean(axis=1, keepdims=True)` gives `(d, 1)` |
| Store k PCA coordinates per image | `(n, k)` | `(k, n)` |

Use the NumPy transpose `.T` to swap the two axes. A reshape alone can mix pixels from different images. Here the two synthetic images have three pixels each.

```python
import numpy as np

X_cols = np.array([[1, 4],    # First pixel of both images
                   [2, 5],
                   [3, 6]])
y = np.array(["A", "B"])
X_rows = X_cols.T              # (3, 2) becomes (2, 3)
assert X_rows.tolist() == [[1, 2, 3], [4, 5, 6]]
assert len(y) == X_rows.shape[0]
assert X_rows[1].tolist() == [4, 5, 6]  # Still image B

X_cols_again = X_rows.T        # Convert back for a column-oriented function
np.testing.assert_array_equal(X_cols_again, X_cols)
np.testing.assert_allclose(X_rows.mean(axis=0), [2.5, 3.5, 4.5])
np.testing.assert_allclose(X_cols.mean(axis=1), X_rows.mean(axis=0))
```

Convert both training and query matrices at the boundary. Keep labels in the same order with shape `(n,)` or `(q,)`. If a teammate returns a coordinate matrix of shape `(k, q)`, transpose it to `(q, k)` before calling the Phase 1 classifier. The demo already stores eigenfaces as columns of a `(d, k)` basis.

Transposing the two-dimensional collection changes where each image sits. It preserves the pixel order within each image. Separately confirm that everyone flattens each grayscale image in the same order. For an image batch of shape `(n, height, width)`, use `images.reshape(n, -1)` to get rows in the agreed row-major pixel order before considering a transpose.

## Replacing the demo model

Keep both teammates' files intact. A small module of your own can call their functions and translate argument order or basis orientation if needed. The evaluation loop takes a module through its `models` argument. It expects these three calls.

| Call | Return |
| --- | --- |
| `fit_pca(X_train, max_k)` | A fitted model object. The demo uses a tuple of mean and basis. |
| `project(X, model, k)` | A matrix with k columns. Subtract the saved training mean exactly once. |
| `predict(X_train, y_train, X_query)` | A vector of predicted IDs. No query labels needed. |

Use the same module for `validation_runs` and `predict_conditions`. In the synthetic run both default to `demo_models`. Start by comparing the teammate functions on the tiny examples in the notebook. PCA vector signs may reverse. Compare the reconstruction or distances instead of requiring a particular sign.

## Keep the real experiment separate

1. Preserve the original synthetic results and write real results to a different folder. Keep the team's designated final test images outside every validation split. Check stable image IDs and duplicates across partitions.
2. If the team has already provided repeated splits, use their indices in place of the simulated split generator. The bundled helper assumes equal counts per ID. With unequal counts or group constraints, use the agreed split rules. Do not silently drop images to make the helper work.
3. Decide the grid before the final test. Centering limits k to at most min(training rows minus one, pixel count). The actual rank can be smaller. Check every split and gallery size. Reduce the grid using training-only feasibility if needed.
4. Validate again on the real development data. The selected synthetic k of 80 has no special status. Record the chosen value before predicting held-out queries. If the team keeps a separate validation set for a fixed final protocol, follow that protocol consistently for both methods.
5. Apply perturbations only to queries. Keep the final basis and the classifier fixed. Score the final labels after predictions are complete. Report clean results, condition-specific drops, uncertainty across validation splits and any protocol limitations separately.

Student 3 owns the evaluation decisions and analysis. The demo model is a temporary way to test those decisions. Real performance remains unmeasured.
