## This project is the source code for PatchMTSC.

<p align="center">
    <img src="Fig/PatchMTSC.png">
</p>    


## macOS on Apple Silicon

From the repository root, use a native arm64 Python 3.11 environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --datasets Libras --epochs 1
```

On Apple Silicon, the default `--device auto` uses MPS when available and CPU otherwise. Use `--device mps` to require Apple GPU acceleration or `--device cpu` to force CPU training. Results and checkpoints are saved under `Results/`.

## Datasets

Run training from the repository root. Use `--datasets` with one name, several names, or `all`.

```sh
python main.py --datasets Libras
python main.py --datasets Libras JapaneseVowels
python main.py --datasets all
```

You can also use `--datasets Libras,JapaneseVowels`. Named datasets run in the order entered, and each name runs once per invocation. The selected datasets share an experiment ID and save their results in their own dataset directories.

With the default `--data_path Dataset/UEA`, `all` selects the 30 indexed UEA datasets plus any additional complete local UEA datasets. With `--data_path Dataset/Segmentation`, `all` selects the dataset subdirectories under that path.

To set the datasets for `python main.py`, edit the `--datasets` default list in `main.py`. Set it to `['Epilepsy']` for one dataset, `['Libras', 'JapaneseVowels']` for multiple datasets, or `['all']` for the entire archive. An explicit dataset selection overrides this default. The `--runs_number True` option selects all datasets when `--datasets` is omitted.

PatchMTSC downloads missing UEA files from the [TSML archive on Zenodo](https://zenodo.org/records/24281548). It saves new datasets under `Dataset/UEA/<name>/` and also reads the legacy `Dataset/UEA/Multivariate_ts/<name>/` layout. The raw cache keeps the original train and test labels. Each run creates a stratified validation split from the official training set using `--val_ratio` and `--seed`. Use `--normalize` to normalize all three splits using statistics from the training split. A legacy `.npy` cache can be used if the original `.ts` files are unavailable. Restore the `.ts` files to recover the original class names and unnormalized values.

To download the original training and test files for all 30 UEA datasets before training, run the following command from the repository root.

```sh
python download_uea.py
```

The script skips existing `.ts` files and attempts the remaining datasets even if a download fails. Run it again to fetch the missing files after a failure or interruption.

## Temporal CNN

PatchMTSC uses three parallel width-3 temporal convolutions with dilation rates of 1, 2, and 4, giving receptive fields of 3, 5, and 9 time steps. The branches share the `4 × emb_size` output channels and concatenate their features before batch normalization, GELU, and cross-channel convolution. Train new checkpoints for this architecture because its temporal convolution weights use a different layout.

## Multi-order MPNN

Each branch aggregates orders 1 through `--mpnn_order`. Starting with the first-order messages, each higher order propagates the previous messages through the row-normalized adjacency. The branch sums independently projected messages from all orders before patch average pooling. Use `--mpnn_order 1` for the first-order model. Loading a lower-order checkpoint initializes the extra projections to zero.

## Training and results

Set the patch step size with `--patch_stride` (default `4`).

Validation runs every `--val_interval` epochs and at the final epoch. `--key_metric loss` (the default) selects the checkpoint with the lowest validation loss. `--key_metric accuracy` selects the checkpoint with the highest validation accuracy. If scores tie, the earlier checkpoint is kept. The test split is evaluated once after reloading `best.pth`. The results also report precision, recall, and F1 as macro averages over the training classes.

```text
Results/UEA/<dataset>/<YYYYMMDD-HHMMSS-id>/
├── configuration.json
├── run_status.json
├── history.csv
├── metrics.json
├── predictions.csv
├── confusion_matrix.csv
└── checkpoints/
    ├── best.pth
    └── last.pth
```

Each dataset gets its own experiment directory under `--output_dir`. Runs using `Dataset/Segmentation` are saved under `Results/Segmentation/`. The experiment ID contains the local start time and a suffix to distinguish simultaneous runs. `run_status.json` stores the batch status. It includes `dataset_status` when the dataset state differs from the batch state, such as when a dataset finishes before the rest of the batch.

`history.csv` stores per-epoch metrics. `metrics.json` stores the selected epoch, its validation and test metrics, sample counts, parameter count, and timing. Training time includes validation and checkpoint saves. The confusion matrix uses true labels as rows and predictions as columns. Both checkpoints include their epoch and optimizer state. When the latest epoch is also the best, the two paths share one checkpoint on filesystems that support hard links.

Rebuild the cross-run summary from the saved artifacts without starting training.

```sh
python main.py --summarize_results --output_dir Results
```

`Results/experiments.csv` lists one row per run and dataset with the status, model settings, validation and test metrics, and relative paths to the artifacts. It reads metrics from `metrics.json` and also supports historical `summary.csv` files and the older `Results/<archive>/<run-id>/<dataset>/` layout. Fields unavailable in the saved artifacts are left blank. The summary can be regenerated after new runs or after moving experiment folders.

The old `--data_path_part`, `--print_interval`, `--console`, `--weight_decay`, `--moving_window`, `--graph_stride`, `--pool_choice`, `--affine`, `--subtract_last`, `--d_model`, `--individual`, `--head_dropout`, and `--enc_in` options were removed because they did not affect the active training or model behavior.

## Credits

Some parts of the Code are taken from [ConvTran](https://github.com/Navidfoumani/ConvTran).
