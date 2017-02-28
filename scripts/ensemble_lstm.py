#!/usr/bin/env python

"""
Predict data with feed forward net trained using the Lasagne library:
https://github.com/Lasagne
"""

from __future__ import print_function
import argparse
import sys
import os
import time

import csv
import numpy as np
from scipy.io import netcdf
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
import theano
import theano.tensor as T

import lasagne

import data_io_func
import NN_func


##########################################################################
#	FUNCTIONS
##########################################################################


############################### Batch iterator ###############################
# This is just a simple helper function iterating over training data in
# mini-batches of a particular size, optionally in random order. It assumes
# data is available as numpy arrays. For big datasets, you could load numpy
# arrays as memory-mapped files (np.load(..., mmap_mode='r')), or write your
# own custom data iteration function. For small datasets, you can also copy
# them to GPU at once for slightly improved performance. This would involve
# several changes in the main program, though, and is not demonstrated here.
def iterate_minibatches_combine(pep, mask, batchsize):
    assert pep.shape[0] == mask.shape[0]
    indices = np.arange(len(pep))
    for start_idx in range(0, len(pep), batchsize):
        excerpt = indices[start_idx:start_idx + batchsize]
        yield pep[excerpt], mask[excerpt], excerpt


def iterate_minibatches_separate(pep, sh2, mask, batchsize):
    assert pep.shape[0] == sh2.shape[0] == mask.shape[0]
    indices = np.arange(len(pep))
    for start_idx in range(0, len(pep), batchsize):
        excerpt = indices[start_idx:start_idx + batchsize]
        yield pep[excerpt], sh2[excerpt], mask[excerpt], excerpt


################################################################################
#	PARSE COMMANDLINE OPTIONS
################################################################################

parser = argparse.ArgumentParser()
parser.add_argument('-test_data', '--testfile',  help="file with data to be predicted")
parser.add_argument('-domain_file', '--domain_file',  help="file with SH2 domain sequences")
parser.add_argument('-encoding', '--encoding',  help="encoding, default = sparse", default="sparse")
parser.add_argument('-blosum', '--blosum', help="file with BLOSUM matrix")
parser.add_argument('-max_pep_seq_length', '--max_pep_seq_length',  help="max peptide sequence length, default = 20",
                    default=20)
parser.add_argument('-n_aa', '--n_aa',  help="number of amino acids to present in each LSTM time step, default = 1",
                    default=1)
parser.add_argument('-out', '--outfile',  help="file to store output table")
parser.add_argument('-ensemblelist', '--ensemblelist', nargs='+', help="list of files that are the ensemble models")
parser.add_argument('-separate', '--separate_pep_sh2', action="store_true",
                    help="Separate the peptide and SH2 so only SH2 goes though the LSTM layer, default = False",
                    default=False)
args = parser.parse_args()

# get testfile:
if args.testfile is not None:
    testfile = args.testfile
else:
    sys.stderr.write("Please specify testfile!\n")
    sys.exit(2)

# get SH2 seuquences:
if args.domain_file is not None:
    domain_file = args.domain_file
    print("# SH2 sequence file: " + args.domain_file)
else:
    sys.stderr.write("Please specify file with SH2 sequences!\n")
    sys.exit(2)

try:
    ENCODING = args.encoding
    print("# encoding: " + str(ENCODING))
except argparse.ArgumentError:
    sys.stderr.write("Problem with sequence encoding specification (option -encoding)!\n")
    sys.exit(2)

if ENCODING == "blosum":
    try:
        blosumfile = args.blosum
        print("# Blosum matrix file: " + str(blosumfile))
    except argparse.ArgumentError:
        sys.stderr.write("Blosum encoding requires blosum matrix file! (option -blosum)!\n")
        sys.exit(2)

try:
    MAX_PEP_SEQ_LEN = int(args.max_pep_seq_length)
except argparse.ArgumentError:
    sys.stderr.write("Problem with max. peptide sequence length specification (option -max_pep_seq_length)!\n")
    sys.exit(2)

try:
    N_AA = int(args.n_aa)
    print("# number of AA / time step: " + str(N_AA))
except argparse.ArgumentError:
    sys.stderr.write("Problem with number of AA / time step specification (option -n_aa)!\n")
    sys.exit(2)

# get outputfile:
if args.outfile is not None:
    outfilename = args.outfile
else:
    sys.stderr.write("Please specify output file!\n")
    sys.exit(2)

# get ensemble list:
if args.ensemblelist is not None:
    ensemble = args.ensemblelist
else:
    sys.stderr.write("Please specify data file with hyper parameters and weight files!\n")
    sys.exit(2)

SEPARATE = args.separate_pep_sh2
if SEPARATE:
    print("# Separating peptide and SH2 so only SH2 goes through the LSTM layer")
else:
    print("# Combining peptide and SH2 so only both go through the LSTM layer")


# constant set for batch size. This is because matrices can get too big for the network to handle in one go.
BATCH_SIZE = 10000

################################################################################
#   LOAD DATA
################################################################################

print("# Loading data...")

sh2_seq = data_io_func.read_sh2_seq(domain_file)
# encode data (list of numpy nd-arrays):
if ENCODING == "sparse":
    X_pep, X_sh2, y = data_io_func.enc_sparse_pep_sh2(testfile, sh2_seq)
elif ENCODING == "blosum":
    blosum = data_io_func.read_blosum_MN(blosumfile)
    X_pep, X_sh2, y = data_io_func.enc_blosum_pep_sh2(testfile, sh2_seq, blosum)
else:
    sys.stderr.write("Encoding has to be either sparse or blosum.\n")
    sys.exit(2)

# get target length:
T_LEN = y[0].shape[0]

# always take max SH2 seq length, even if peptide sequence length is restricted:
MAX_SH2_SEQ_LEN = len(max(X_sh2, key=len))

if MAX_PEP_SEQ_LEN == -1:
    # no length restraint -> find max length in data set
    MAX_PEP_SEQ_LEN = len(max(X_pep, key=len))
else:
    # remove peptides with length longer than max peptide length:
    idx = [i for i, x in enumerate(X_pep) if len(x) > MAX_PEP_SEQ_LEN]
    X_pep = [i for j, i in enumerate(X_pep) if j not in idx]
    X_sh2 = [i for j, i in enumerate(X_sh2) if j not in idx]
    y = [i for j, i in enumerate(y) if j not in idx]

n_pep = len(X_pep)
print("# len X pep: " + str(n_pep))

# save sequences as np.ndarray instead of list of np.ndarrays:
# for LSTM we need pep + space + MHC and mask
if SEPARATE:
    X_pep, X_sh2, X_mask = \
        data_io_func.pad_pep_sh2_mask_multi_separate(X_pep, X_sh2, MAX_PEP_SEQ_LEN, MAX_SH2_SEQ_LEN, N_AA)
    N_PEP_FEATURES = X_pep.shape[2]
    # features of sh2 used in shaping LSTM layer. This is not 21 if n_aa is more than 1
    N_SH2_FEATURES = X_sh2.shape[2]

    print("# X_pep shape: " + str(X_pep.shape))
    print("# X_sh2 shape: " + str(X_sh2.shape))
    print("# X_mask shape: " + str(X_mask.shape))
else:
    X, X_mask = data_io_func.pad_pep_sh2_mask_multi(X_pep, X_sh2, MAX_PEP_SEQ_LEN, MAX_SH2_SEQ_LEN, N_AA)
    N_PEP_FEATURES = X.shape[2]
    N_SH2_FEATURES = X.shape[2]

    print("# X shape: " + str(X.shape))
    print("# X_mask shape: " + str(X_mask.shape))


y = data_io_func.pad_seqs(y, T_LEN)

print("# N_PEP_FEATURES: " + str(N_PEP_FEATURES))
print("# N_SH2_FEATURES: " + str(N_SH2_FEATURES))
print("# y shape: " + str(y.shape))

# save Amino Acid sequences of peptides and save a list of domain names for each peptide:
pep_aa, sh2_domain = data_io_func.get_pep_aa_sh2(testfile, sh2_seq, MAX_PEP_SEQ_LEN)


################################################################################
#   PREDICT SINGLE NETWORKS
################################################################################

# variable to store predictions in:
all_pred = np.zeros((len(ensemble), n_pep))

# go through each net and predict:
# this count parameter is different from the one separating different hyper param configurations
count = 0
old_hyper_params = ''

for paramfile in ensemble:

    # LOAD PARAMETERS:----------------------------------------------------------
    # load parameters of best model:
    best_params = np.load(paramfile)['arr_0']
    ARCHITECTURE = np.load(paramfile)['arr_1']
    hyper_params = np.load(paramfile)['arr_2']

    print("# hyper params")
    print(hyper_params)

    print("# Build network")

    # BUILD NETWORK AND COMPILE TRAINING FUNCTION:------------------------------
    if set(hyper_params) != set(old_hyper_params):
        if ARCHITECTURE == "lstm":

            print("# Building new lstm network")

            # temp change because different configurations of hyper params have been used
            if len(hyper_params) == 7:
                N_PEP_FEATURES = int(hyper_params[0])
                N_SH2_FEATURES = int(hyper_params[0])
                N_LSTM = int(hyper_params[1])
                ACTIVATION = hyper_params[2]
                DROPOUT = float(hyper_params[3])
                N_HID = int(hyper_params[4])
                W_INIT = hyper_params[5]
                if SEPARATE:
                    assert hyper_params[6] == 'True'
                else:
                    assert hyper_params[6] == 'False'
            elif len(hyper_params) == 8:
                N_PEP_FEATURES = int(hyper_params[0])
                N_SH2_FEATURES = int(hyper_params[1])
                N_LSTM = int(hyper_params[2])
                ACTIVATION = hyper_params[3]
                DROPOUT = float(hyper_params[4])
                N_HID = int(hyper_params[5])
                W_INIT = hyper_params[6]
                if SEPARATE:
                    assert hyper_params[7] == 'True'
                else:
                    assert hyper_params[7] == 'False'
            else:
                sys.stderr.write("Bad hyper param configuration used!\n")
                sys.exit(2)

            if SEPARATE:
                network, in_pep, in_sh2, in_sh2_mask = \
                    NN_func.build_lstm(n_pep_features=N_PEP_FEATURES, n_sh2_features=N_SH2_FEATURES, n_lstm=N_LSTM,
                                       activation=ACTIVATION, dropout=DROPOUT, n_hid=N_HID, w_init=W_INIT,
                                       n_pep_len=MAX_PEP_SEQ_LEN, separate=SEPARATE)
            else:
                network, in_pep_sh2, in_pep_sh2_mask = \
                    NN_func.build_lstm(n_pep_features=N_PEP_FEATURES, n_sh2_features=N_SH2_FEATURES, n_lstm=N_LSTM,
                                       activation=ACTIVATION, dropout=DROPOUT, n_hid=N_HID, w_init=W_INIT,
                                       n_pep_len=MAX_PEP_SEQ_LEN, separate=SEPARATE)
        else:
            sys.stderr.write("Unknown architecture specified (option -architecture)!\n")
            sys.exit(2)

        # COMPILE PREDICTION FUNCTION-----------------------------------------------
        prediction = lasagne.layers.get_output(network, deterministic=True)

        # compile validation function:

        if SEPARATE:
            pred_fn = theano.function([in_pep.input_var, in_sh2.input_var, in_sh2_mask.input_var], prediction,
                                      allow_input_downcast=True)
        else:
            pred_fn = theano.function([in_pep_sh2.input_var, in_pep_sh2_mask.input_var], prediction,
                                      allow_input_downcast=True)

    print("# Set weights")
    # SET WEIGHTS---------------------------------------------------------------
    # get current parameters:
    params = lasagne.layers.get_all_param_values(network)

    # check if dimensions match:
    assert len(best_params) == len(params)
    for j in range(0, len(best_params)):
        assert best_params[j].shape == params[j].shape
    # set parameters in network:
    lasagne.layers.set_all_param_values(network, best_params)

    print("# Run forward pass")
    # RUN FORWARD PASS----------------------------------------------------------
    # predict validation set:
    if SEPARATE:
        for batch in iterate_minibatches_separate(X_pep, X_sh2, X_mask, BATCH_SIZE):
            x_pep, x_sh2, x_mask, excerpt = batch
            all_pred[count][excerpt] = pred_fn(x_pep, x_sh2, x_mask).flatten()
    else:
        for batch in iterate_minibatches_combine(X, X_mask, BATCH_SIZE):
            x, x_mask, excerpt = batch
            all_pred[count][excerpt] = pred_fn(x, x_mask).flatten()

    old_hyper_params = hyper_params
    count += 1


# calculate mean predictions:
pred = np.mean(all_pred, axis=0)

################################################################################
#   PRINT RESULTS TABLE
################################################################################
print("# Printing results...")
assert pred.shape[0] == y.shape[0] == len(pep_aa) == len(sh2_domain)
outfile = open(outfilename, "w")

outfile.write("peptide\tSH2\tprediction\ttarget\n")
y = y.flatten()
for i in range(0, len(pep_aa)):
    outfile.write(pep_aa[i] + "\t" + sh2_domain[i] + "\t" + str(pred[i]) + "\t" + str(y[i]) + "\n")

# calculate PCC:
pcc, pval = pearsonr(pred.flatten(), y.flatten())
# calculate AUC:
y_binary = y >= 0.5
if all(y_binary) or not any(y_binary):
    auc = "nan"
else:
    auc = roc_auc_score(y_binary, pred.flatten())

outfile.write("# PCC: " + str(pcc) + " p-value: " + str(pval) + " AUC: " + str(auc) + "\n")
outfile.close()

print("# Done!")
