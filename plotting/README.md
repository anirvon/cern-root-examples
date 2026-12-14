# Plot and inspect ROOT histograms

Use ROOT 6 with PyROOT, a C++17 compiler and GNU Make.
Run these commands from the `plotting` directory.

```bash
make
./Print_AMS data_samples/layers.root
python3 print_proton_y_pT.py data_samples/protons.root
./Print_canvas_primitives
```

The [data_samples](data_samples/) directory contains four files with synthetic data.

| Input file | Contents |
| --- | --- |
| [layers.root](data_samples/layers.root) | 20 `TH1F` histograms. Layers 0 to 3 and 16 to 19 measure x. Layers 4 to 15 measure y. |
| [protons.root](data_samples/protons.root) | The `TH2D` histogram `proton_y_pT` shows rapidity and transverse momentum. |
| [protons_extended.root](data_samples/protons_extended.root) | A second proton sample with `proton_y_pT`, `multiplicity` and `momentum_pT`. |
| [comparison.root](data_samples/comparison.root) | Canvas `c` shows simulated cross sections on `pad0` and ratios on `pad1`. |

## Plot the histograms

Both programs create `plots/` if necessary.
`Print_AMS` uses [Plotting.h](includes/Plotting.h) to save one PNG per projection, such as `plots/hist_layer_00_x.png`.
For each layer, it looks for an x projection, a y projection or both. The names use two digits, as in `layer_00_x` and `layer_04_y`.

`print_proton_y_pT.py` reads `proton_y_pT` and saves `plots/proton_y_pT.png`.
To replace the PNG with the second proton sample, run `python3 print_proton_y_pT.py data_samples/protons_extended.root`.

## Inspect a canvas

`Print_canvas_primitives` lists the objects on canvas `c` in `data_samples/comparison.root`.
On `pad0`, look for the multigraph `samples` and the graphs `model_a` and `model_b`.
On `pad1`, look for `ratio_a` and `ratio_b`.
You can also specify the file and canvas name, as in `./Print_canvas_primitives data_samples/comparison.root c`.

## Generate the samples

Run `./make_sample` to create the four ROOT files in `data_samples/` with fixed random seeds.
This command replaces existing files with the same names.
