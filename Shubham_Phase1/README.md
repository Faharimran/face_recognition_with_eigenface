# Student 3 | Eigenfaces | Phase 1

**Everything in this folder uses synthetic data.** The 16 IDs are generated grayscale drawings. The scores verify the experiment code. They cannot establish accuracy on photographs or determine how many eigenfaces to keep on your team's dataset.

## Start here

1. Extract the entire ZIP. Keep the files together.
2. Open **Phase_1_report.pdf** for the results and their limitations. No software installation is needed to read the PDF or view the PNG charts.
3. Open **Walkthrough.ipynb** in VS Code with the Jupyter extension or in JupyterLab for worked examples. It includes the saved outputs. Each exercise explains the input, the calculation and the expected result.
4. Read **TEAM_HANDOFF.md** when your teammates have code ready. No teammate files are required for these exercises.

## Run it yourself

Use Python 3.11 or 3.12. Open a terminal in the folder containing this README. An internet connection is needed only for initial package installation. The experiments generate their own data.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe run_phase1.py
.\.venv\Scripts\python.exe verify_results.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
.venv/bin/python run_phase1.py
.venv/bin/python verify_results.py
```

The runner regenerates the data, CSVs and figures in `synthetic_results/` and replaces existing files of those names. Copy that folder before changing settings. The audit checks the original study design and reference counts. If you change the design, revise the expected values too. The PDF, notebook outputs and test log are snapshots of the supplied run.

For a separate Jupyter installation, use the same environment's Python with `-m pip install jupyterlab` and then `-m jupyterlab`. Select the project environment as the kernel. To rebuild the PDF for the original settings, use `-m pip install reportlab` and run `build_report.py` with that Python. The PDF script contains fixed interpretations of this run and checks key figures before typesetting. Jupyter and ReportLab are optional. The experiment requires only NumPy, pandas and Matplotlib.

The reference run used Python 3.12.14, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. The report used ReportLab 4.4.9.

## Check recognition errors

Each label vector has shape `(n,)` with one ID per image in the same order. The error rate is the number of incorrect predictions divided by n. It equals one minus accuracy. The positions of the errors start at zero.

```python
from evaluation import error_rate, misclassified_indices

truth = [1, 2, 3, 4]
guesses = [1, 2, 2, 4]
assert error_rate(truth, guesses) == 0.25
assert misclassified_indices(truth, guesses).tolist() == [2]
```

The third image is wrong, so its index is 2. With zero errors, the result is an empty integer array. If the inputs came from a filtered table, the indices refer to positions within that table. Use `part.iloc[indices]` to get its misclassified rows. The supplied clean synthetic PCA run has 12 errors in 64 queries, an error rate of 18.75%.

## Optional scikit-learn verification

The main experiments require only the three packages in `requirements.txt`. Test discovery automatically runs two extra checks when scikit-learn is installed and skips them otherwise. The checks compare our accuracy and confusion matrix with `sklearn.metrics.accuracy_score` and `sklearn.metrics.confusion_matrix` on a known example and all 22 saved synthetic condition and method combinations. They only read predictions and cannot change the selected k.

To run just these two checks, use the Python interpreter from the same virtual environment as above. With that environment active, run

```bash
python -m pip install scikit-learn
python -m unittest -v test_sklearn
```

## What was completed

| Step | File to read | Check or output |
| --- | --- | --- |
| Calculate recognition accuracy | evaluation.py | Three matches out of four give 0.75 |
| Calculate error rate and find wrong guesses | evaluation.py | A mistake on the third of four images gives 0.25 and index 2 |
| Check matching and PCA on tiny arrays | demo_models.py | Known distances and exact one-component reconstruction |
| Generate data and repeat balanced splits | synthetic.py | 256 drawings, five splits, stable row indices |
| Select k and break ties | experiments.py, evaluation.py | 13 choices, highest mean validation accuracy, smallest k in a tie |
| Vary training size | experiments.py | Six nested gallery sizes with k fixed at 8 |
| Change lighting and hide parts of a query | robustness.py | Four lighting factors and six black bands plus clean |
| Compare raw and projected data | run_phase1.py | One refit, two methods, identical held-out queries |
| Inspect errors | evaluation.py, figures.py | ID confusion counts, 12 clean PCA errors and five charts |
| Verify the implementation | test_evaluation.py, test_phase1.py, test_sklearn.py, verify_results.py | 33 core tests, 2 optional scikit-learn tests and an audit of saved results |

## Reading the numbers

- **Validation** gives k = 80 with 70.00% mean accuracy. A k of 20 was one correct decision behind across 160 repeated validation decisions. Those decisions overlap across splits. The whiskers show sample standard deviation across splits.
- **Clean held-out** gives 52/64 correct with PCA and 50/64 with raw pixels. The final gallery includes all 192 development rows, whereas a validation training gallery contains 160. Comparing the validation and test percentages alone cannot establish that refitting helped.
- **Robustness** uses the same 64 queries for 11 conditions with two methods. This produces 1,408 predictions on 64 distinct queries. A top-half mask gives 4/64 with PCA, a 75 percentage point drop from 52/64. A lower score can reflect the artificial edges or intensity shift as well as missing features.
- **Training size** uses a separate controlled check. The one-image gallery has 16 examples, so centered PCA can have at most 15 independent directions. Eight is feasible for every gallery. This experiment does not tune the final model.

## Reproducible protocol

The data seed is 31415. Each ID has 16 independently varied drawings from the same template. The first 12 per ID are for development and the last four are held out. Every ID appears in both sets. This tests identification of known IDs.

1. For seeds 11, 22, 33, 44 and 55, shuffle the 12 development rows per ID. Hold two out for validation. Each split has 160 training rows and 32 validation rows.
2. Fit PCA on training rows alone. Evaluate k in `[1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 100]`. The row with the largest mean validation accuracy wins. For equal scores within 1e-12 take the smaller dimension.
3. Separately, train on the first 1, 2, 4, 6, 8 and 10 training rows per ID in that split. Refit PCA for each size. Keep the same validation rows.
4. Freeze k. Refit the mean and PCA basis on the full development pool. Produce all test predictions without test labels. Apply each perturbation to a fresh copy or transformation of the clean queries.
5. Reveal the final test IDs for scoring. Never use these scores to revise the candidate list, split choices, data generation, k or other settings.

## Where the evidence is stored

All paths below are inside `synthetic_results/`. CSVs open in an ordinary spreadsheet viewer. Accuracy and standard deviations are fractions. Multiply by 100 for percentages. The column `drop_pp` already contains percentage points.

| File | Contents |
| --- | --- |
| synthetic_images.npz | X_dev, y_dev, X_test, y_test and image_shape |
| split_membership.csv | Each development row in each split. A train_rank of 0 means validation. For gallery size m use ranks 1 through m. |
| validation_k_runs.csv | 65 validation accuracies, one per seed and k |
| validation_k.csv | Mean, sample SD, split count and selected flag by k |
| training_size_runs.csv, training_size.csv | 30 measured scores and six summaries |
| test_predictions.csv | Query, actual ID, predicted ID and correctness for each condition and method |
| test_conditions.csv | Counts, accuracy and drop from each method's own clean score |
| clean_pca_confusion.csv | Rows are actual IDs and columns are predicted IDs |
| accuracy_by_k.png, accuracy_by_size.png | Validation plots |
| query_examples.png, robustness.png, confusion_matrix.png | Held-out transformations, scores and error patterns |

The two data arrays have separate indices. For example, development row 0 and test row 0 are different images. Use `np.load("synthetic_results/synthetic_images.npz", allow_pickle=False)` to read the arrays. The saved verification output is in `verification.txt`.
