## This project is the source code for PatchMTSC.

<p align="center">
    <img src="Fig/PatchMTSC.png">
</p>    


## macOS on Apple Silicon

From the repository root, use a native arm64 Python 3.11 environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos.txt
python main.py --single_dataset Libras --epochs 1
```

On Apple Silicon, the default `--device auto` uses MPS when available and CPU otherwise. Use `--device mps` to require Apple GPU acceleration or `--device cpu` to force CPU training. Results and checkpoints are saved under `Results/`.

On other platforms, install the shared dependencies with `python -m pip install -r requirements.txt`.

## Datasets

Run training from the repository root and select a UEA dataset by name.

```sh
python main.py --single_dataset Libras
```

PatchMTSC downloads missing UEA files from the [TSML archive on Zenodo](https://zenodo.org/records/24281548). It saves new datasets under `Dataset/UEA/<name>/` and also reads the legacy `Dataset/UEA/Multivariate_ts/<name>/` layout. The raw cache keeps the original train and test labels. Each run creates a stratified validation split from the official training set using `--val_ratio` and `--seed`. Use `--normalize` to normalize all three splits using statistics from the training split. A legacy `.npy` cache can be used if the original `.ts` files are unavailable. Restore the `.ts` files to recover the original class names and unnormalized values.

With `--runs_number True`, the program processes all 30 UEA datasets and downloads each one as it is needed.

## Temporal CNN

PatchMTSC uses three parallel width-3 temporal convolutions with dilation rates of 1, 2, and 4, giving receptive fields of 3, 5, and 9 time steps. The branches share the `4 × emb_size` output channels and concatenate their features before batch normalization, GELU, and cross-channel convolution. Train new checkpoints for this architecture because its temporal convolution weights use a different layout.

## Multi-order MPNN

Both MPNN branches build a graph from the cosine similarities of projected patch nodes. Neighbor weights use a row-wise softmax of cosine similarity divided by `--graph_temperature` (default 0.2), and a unit self-loop is added after normalization. Set a smaller positive temperature to concentrate weight on more similar neighbors.

Each branch aggregates orders 1 through `--mpnn_order`. Starting with the first-order messages, each higher order propagates the previous messages through the row-normalized adjacency. The branch sums independently projected messages from all orders before patch average pooling. Use `--mpnn_order 1` for the first-order model. Loading a lower-order checkpoint initializes the extra projections to zero.

## Training and results

Validation runs every `--val_interval` epochs and at the final epoch. `--key_metric` selects the best validation checkpoint and defaults to accuracy. Loss is minimized, and accuracy, precision, recall, and F1 are maximized. Precision, recall, and F1 are macro averages over the training classes. If scores tie, the earlier checkpoint is kept. The test split is evaluated once after reloading `best.pth`.

```text
Results/<archive>/<run-id>/
├── configuration.json
├── summary.csv
└── <dataset>/
    ├── configuration.json
    ├── history.csv
    ├── metrics.json
    ├── predictions.csv
    ├── confusion_matrix.csv
    ├── checkpoints/
    │   ├── best.pth
    │   └── last.pth
    └── tensorboard/
```

Each invocation creates a new run directory under `--output_dir`. The summary has one row per completed dataset. Per-dataset files record the effective configuration, per-epoch metrics, the selected validation and test scores, and one prediction per test sample. The confusion matrix uses true labels as rows and predictions as columns. Both checkpoints record their epoch and optimizer state.

The old `--data_path_part`, `--print_interval`, `--console`, `--weight_decay`, `--moving_window`, `--graph_stride`, `--pool_choice`, `--affine`, `--subtract_last`, `--d_model`, `--individual`, `--head_dropout`, and `--enc_in` options were removed because they did not affect the active training or model behavior.

## Credits

Some parts of the Code are taken from [ConvTran](https://github.com/Navidfoumani/ConvTran).
