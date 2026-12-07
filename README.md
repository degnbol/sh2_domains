# sh2_domains

Prediction of peptide binding to SH2 domains with neural networks (DTU, 2017).

- `scripts/`: training (`train_*.py`), ensemble prediction (`ensemble_*.py`) and summaries (`summary_*.py`) for feed-forward, CNN and LSTM networks, written with [Lasagne](https://github.com/Lasagne/Lasagne) and Theano.
- `shell_scripts/`: job submission to the DTU compute cluster.
- `data/SH2_martin/`: binding data (log-ratio values) for each SH2 domain, and the cross-validation partitions.
- `work/`: one folder for each experiment. Each `README.txt` gives the hyperparameters and the commands that were run, for example leave-one-domain-out tests and alanine scans of the Gads and Src SH2 domains.
