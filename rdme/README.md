# Multigrid finite state projection for the RDME

Recorded results and figure sources for **A Multigrid Finite State Projection
Algorithm for the Solution of the Reaction-Diffusion Master Equation**, by Aditya
Dendukuri and Linda Petzold, Department of Computer Science, University of
California, Santa Barbara.

## Rebuilding the figures

You need gnuplot with the `pdfcairo` terminal. From this `rdme` directory, run:

```sh
for f in paper/figures/*.gp; do gnuplot "$f"; done
```

Each `.gp` script writes the PDF of the same name to `paper/figures`. To rebuild a
single figure, run `gnuplot paper/figures/<name>.gp`. The three schematic figures
are TikZ sources in the same folder.

## Data

Most plot data is embedded in the scripts. The transfer-sparsity plots read the
exported transfers in `paper/data/transfer_sparsity`. The scripts only replot
recorded results; they don't rerun the simulations. `SOURCE_MANIFEST.json` lists
the SHA-256 hash of every shipped file.
