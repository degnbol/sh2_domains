################################################################################
#	EXPERIMENT SETUP
################################################################################

# prepare hyper parameter file:

echo -e "architecture\tupdate\tactivation\tweight_init\tdata_encoding\tdropout\tlearning_rate\tn_hidden\tepochs\tbatch_size" > work/feed_forward/blosum_lr_0.05_hid_20_sigmoid_1/hyper_params.txt
echo -e "feed_forward\tsgd\tsigmoid\tchoice\tblosum\t0.0\t0.05\t20\t500\t20" >> work/feed_forward/blosum_lr_0.05_hid_20_sigmoid_1/hyper_params.txt


################################################################################
#	TRAIN NET
################################################################################

./shell_scripts/submit_training_jobs_feed_forward.sh \
    /home/projects/vaccine/people/s134801/sh2_domains/work/feed_forward/blosum_lr_0.05_hid_20_sigmoid_1/domains \
    /home/projects/vaccine/people/s134801/sh2_domains/data/SH2_DATA3/partitions/sigmoid_1 \
    /home/projects/vaccine/people/s134801/sh2_domains/scripts/train_feed_forward.py \
    hyper_params.txt


################################################################################
#   PREDICT NETS
################################################################################

./shell_scripts/submit_ensemble_jobs_feed_forward.sh \
    /home/projects/vaccine/people/s134801/sh2_domains/work/feed_forward/blosum_lr_0.05_hid_20_sigmoid_1/domains \
    /home/projects/vaccine/people/s134801/sh2_domains/data/SH2_DATA3/partitions/sigmoid_1 \
    /home/projects/vaccine/people/s134801/sh2_domains/scripts/train_feed_forward.py \
    hyper_params.txt


cd /home/projects/vaccine/people/s134801/sh2/pan_spec/pan_DATA1_200_1/

# collect results

head -1 test/t.0.lstm.txt > test/all_lstm.txt
cat test/t.0.lstm.txt test/t.1.lstm.txt test/t.2.lstm.txt test/t.3.lstm.txt \
test/t.4.lstm.txt | grep -v '#' | grep -v 'peptide' >> test/all_lstm.txt

# now download test/all_lstm.txt and import in R to look at it.
# from local:

scp s134801@computerome.cbs.dtu.dk:/home/projects/vaccine/people/s134801/sh2/pan_spec/pan_DATA1_200_1/test/all_lstm.txt "/Users/christian/Google Drev/Bachelor's thesis/Python/"
