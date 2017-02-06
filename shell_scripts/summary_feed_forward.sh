#!/bin/bash

###################################################################################
#  Get arguments
###################################################################################

echo "Args: " $1

if [ -z "$1" ]; then
    echo "Path to main directory missing!"
    exit
else
    DIR=$1
fi

echo "Args: " $2

if [ -z "$2" ]; then
    echo "Path to script missing!"
    exit
else
    script=$2
fi

echo "Args: " $3

if [ -z "$3" ]; then
    echo "Path to hyper param file missing!"
    exit
else
    hp_file=$3
fi

echo "Args: " $4

if [ -z "$4" ]; then
    echo "No transformation specified so there will be no inverse transformation performed."

    if [ -n "$5" ]; then
        echo "Args: " $5
        echo "Beta is ignored since it should not be specified when no inverse transformation is performed."
    fi

else
    transform=$4

    echo "Args: " $5

    if [ -z "$5" ]; then
        echo "No beta given so the default is used for the inverse transformation."
    else
        beta=$5
    fi
fi




################################################################################
#  Main
################################################################################

# count is changing to allow for multiple setting in the same hyper param file on separate lines
count=0

while read l; do
    # get parameter values
    line=(${l//$'\t'/:})
    IFS=':' read -a h_params <<< "$line"

    arch="${h_params[0]}"
    data_enc="${h_params[4]}"
    learning_rate="${h_params[6]}"
    n_hid="${h_params[7]}"

    if [ "$arch" != "architecture" ];then

        let count=count+1


        # collect all predictions in a single file

        for domain in $DIR/domains/*
        do
            TESTDIR="$domain/test"

            # put header into a new collection file
            head -1 $TESTDIR/t.0.feed_forward.$count.txt > $TESTDIR/all_feed_forward.$count.txt

            # add each test set prediction and target value row to the file
            CVfolds="0 1 2 3 4"
            for t in $CVfolds
            do
                cat $TESTDIR/t.$t.feed_forward.$count.txt | grep -v '#' | grep -v 'peptide' >> $TESTDIR/all_feed_forward.$count.txt
            done
        done

        # create summary file with overview of performance for each SH2 domain

        cmd="OMP_NUM_THREADS=1 \
                THEANO_FLAGS=blas.ldflags=\"-L/home/projects/vaccine/people/vaju/thinnode_openBLAS/lib/ -lopenblas\" \
                /home/projects/vaccine/people/vaju/anaconda/bin/python \
                $script \
                -work_dir $DIR/domains \
                -prediction_file test/all_feed_forward.$count.txt \
                -out $DIR/summary.$count.txt \
                -data_enc $data_enc \
                -lr $learning_rate \
                -n_hid $n_hid"

        if [ -n "$transform" ]; then
           cmd="$cmd \
           -transform $transform"
        fi

        if [ -n "$beta" ]; then
           cmd="$cmd \
           -beta $beta"
        fi

        rm -f $DIR/logs/cmds/sum_cmds.$count.sh
        echo "#!/bin/bash" >> $DIR/logs/cmds/sum_cmds.$count.sh
        echo $cmd >> $DIR/logs/cmds/sum_cmds.$count.sh
        echo "sleep 60" >> $DIR/logs/cmds/sum_cmds.$count.sh
        echo "exit 0" >> $DIR/logs/cmds/sum_cmds.$count.sh
        rm -f $DIR/logs/error/sum_err.$count.txt
        rm -f $DIR/logs/out/sum_out.$count.txt

        qsub -W group_list=vaccine -A vaccine -N sum.feed_forward.$count.log -e $DIR/logs/error/sum_err.$count.txt -o $DIR/logs/out/sum_out.$count.txt -l nodes=1:ppn=1:thinnode,mem=10gb,walltime=1:00:00 $DIR/logs/cmds/sum_cmds.$count.sh

        # wait before submitting next job to give it time to compile
        sleep 3
    fi
done < $DIR/$hp_file




