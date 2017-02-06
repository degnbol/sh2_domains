#!/usr/bin/env python

"""
Calculates the Pearson Correlation Coefficient for each combination of hyper parameters to find to
find the best combination. They are collected in a single file that can afterwards be imported into excel to see any
patterns.
"""

import argparse
import sys
import os
import numpy as np
from scipy.stats import pearsonr
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

################################################################################
#  PARSE COMMANDLINE OPTIONS
################################################################################

parser = argparse.ArgumentParser()
parser.add_argument('-work_dir', '--working_directory',  help="Directory containing all domains")
parser.add_argument('-prediction_file', '--prediction_file', help="File containing all peptides, their prediction and target value")
parser.add_argument('-out', '--outfile',  help="File to store output table")
parser.add_argument('-data_enc', '--data_encoding', help="Encoding of peptides with either sparse or BLOSUM")
parser.add_argument('-lr', '--learning_rate', help="Learning rate used for the models")
parser.add_argument('-n_hid', '--hidden_nodes', help="Number of hidden nodes used")
args = parser.parse_args()

# get data file:
if args.working_directory is not None:
    work_dir = args.working_directory
else:
    sys.stderr.write("Please specify working directory!\n")
    sys.exit(2)

if args.prediction_file is not None:
    prediction_file = args.prediction_file
else:
    sys.stderr.write("Please specify prediction file!\n")
    sys.exit(2)

# get outfile:
if args.outfile is not None:
    outfile = args.outfile
else:
    sys.stderr.write("Please specify output file!\n")
    sys.exit(2)

if args.data_encoding is not None:
    data_encoding = args.data_encoding
else:
    sys.stderr.write("Please specify data encoding!\n")
    sys.exit(2)

if args.learning_rate is not None:
    learning_rate = args.learning_rate
else:
    sys.stderr.write("Please specify learning rate!\n")
    sys.exit(2)

if args.hidden_nodes is not None:
    n_hid = args.hidden_nodes
else:
    sys.stderr.write("Please specify number of hidden nodes!\n")
    sys.exit(2)

################################################################################
#  MAIN
################################################################################

# get list of domains
domains = []
sublist = os.listdir(work_dir)
for sub in sublist:
    if os.path.isdir(work_dir + '/' + sub) and sub[0] != '.':
        domains.append(sub)

# open file
with open(outfile, 'w') as out:
    # write header
    out.write("SH2\tPCC\tspearman\tAUC\tdata_encoding\tlearning_rate\thidden_nodes\n")

    for domain in domains:

        filepath = work_dir + '/' + domain + '/' + prediction_file
        print("Filepath is " + filepath)
        # check if file is present
        if not os.path.isfile(filepath):
            print("File missing.")
            continue

        # collect data from file
        pred = []
        y = []
        with open(filepath, 'r') as predfile:
            # skip header
            next(predfile)

            for line in predfile:
                l = line.strip().split()
                pred.append(float(l[2]))
                y.append(float(l[3]))

        pred = np.array(pred)
        y = np.array(y)
        assert pred.shape[0] == y.shape[0]

        print("calculate PCC, spearman and AUC.")
        # PCC
        pcc, pval = pearsonr(pred.flatten(), y.flatten())
        # spearman
        spear, pval2 = spearmanr(pred.flatten(), y.flatten())
        # AUC
        y_binary = np.where(y >= 0.5, 1, 0)
        auc = roc_auc_score(y_binary.flatten(), pred.flatten())

        # save to file
        out.write(domain + '\t' + str(pcc) + '\t' + str(spear) + '\t' + str(auc) + '\t' + data_encoding + '\t' +
                  learning_rate + '\t' + n_hid + '\n')






