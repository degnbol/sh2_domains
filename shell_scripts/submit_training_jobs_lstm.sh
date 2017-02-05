#!/bin/bash

# the same as feed forward except it requires a file in the DATA folder named "sh2_sequences" having the used sh2
# domains and their sequences

###################################################################################
# GET ARGUMENTS
###################################################################################

echo "Args: " $1

if [ -z "$1" ]; then
    echo "Path to working directory missing!"
    exit
else
    DIR=$1
fi

echo "Args: " $2

if [ -z "$2" ]; then
    echo "Path to data directory missing!"
    exit
else
    DATA=$2
fi

echo "Args: " $3

if [ -z "$3" ]; then
    echo "Path to sh2 sequences file missing!"
    exit
else
    sh2_seq=$3
fi

echo "Args: " $4

if [ -z "$4" ]; then
    echo "Path to python script missing!"
    exit
else
    script=$4
fi


echo "Args: " $5

if [ -z "$5" ]; then
    echo "Hyper parameter file missing!"
    exit
else
    hp_file=$5
fi

################################################################################
#   MAKE FOLDERS
################################################################################

if [ ! -d $DIR/results ]; then
  mkdir $DIR/results
fi
if [ ! -d $DIR/results/training ]; then
  mkdir $DIR/results/training
fi
if [ ! -d $DIR/results/training/pred ]; then
  mkdir $DIR/results/training/pred
fi
if [ ! -d $DIR/results/training/params ]; then
  mkdir $DIR/results/training/params
fi
if [ ! -d $DIR/logs ]; then
  mkdir $DIR/logs
fi
if [ ! -d $DIR/logs/cmds ]; then
  mkdir $DIR/logs/cmds
fi
if [ ! -d $DIR/logs/error ]; then
  mkdir $DIR/logs/error
fi
if [ ! -d $DIR/logs/out ]; then
  mkdir $DIR/logs/out
fi

################################################################################
#   TRAIN CNNs
################################################################################

seed=0
CVfolds="0 1 2 3 4"

count=0

while read l; do

    echo "reading a line in the hyper param file"

    # get parameter values
    line=(${l//$'\t'/:})
    IFS=':' read -a h_params <<< "$line"

    arch="${h_params[0]}"
    update="${h_params[1]}"
    activation="${h_params[2]}"
    winit="${h_params[3]}"
    data_enc="${h_params[4]}"
    dropout="${h_params[5]}"
    learning_rate="${h_params[6]}"
    n_hid="${h_params[7]}"
    n_lstm="${h_params[8]}"
    epochs="${h_params[9]}"
    batch_size="${h_params[10]}"
    n_aa="${h_params[11]}"

    if [ "${h_params[0]}" != "architecture" ];then
        let count=count+1

        echo "hyper params are set."

        # t is iterating over all five testing/evaluation partitions. v iterates over validation partitions.
        # they don't iterate over the same number. This means that 20 models are made in total.

        for t in $CVfolds
        do
            for v in $CVfolds
            do
                if [ "$v" != "$t" ];then

                    # set seed:
                    let seed=seed+1

                    # check if training was already finished:
                    if [ -s $DIR/training/pred/pred.t.$t.v.$v.$arch.$count.txt ];then
                        check=`tail -1 $DIR/training/pred/pred.t.$t.v.$v.$arch.$count.txt`
                    else
                        check="0"
                    fi

                    if [ "$check" != "# Done!" ];then

                        rm -f $DIR/training/pred/pred.t.$t.v.$v.$arch.$count.txt
                        rm -f $DIR/training/params/params.t.$t.v.$v.$arch.$count.npz

                        # get data:
                        # a little confusing, tdata is training data so that t does not stand for testing.
                        tdata="$DATA/t.$t.v.$v"
                        vdata="$DATA/c00$v"

                        # ,config.cxx=/usr/bin/g++
                        cmd="OMP_NUM_THREADS=1 \
                                THEANO_FLAGS=blas.ldflags=\"-L/home/projects/vaccine/people/vaju/thinnode_openBLAS/lib/ -lopenblas\" \
                                /home/projects/vaccine/people/vaju/anaconda/bin/python \
                                $script \
                                -training_data $tdata \
                                -validation_data $vdata \
                                -sh2_seq $sh2_seq \
                                -encoding $data_enc \
                                -blosum /home/projects/vaccine/people/vaju/DATA/MHCI/BLOSUM50 \
                                -max_pep_seq_length -1 \
                                -epochs $epochs \
                                -model_out $DIR/training/params/params.t.$t.v.$v.$arch.$count.npz \
                                -architecture $arch \
                                -update $update \
                                -activation $activation \
                                -w_init $winit \
                                -dropout $dropout \
                                -learning_rate $learning_rate \
                                -n_lstm $n_lstm \
                                -n_hid $n_hid \
                                -batch_size $batch_size \
                                -seed $seed \
                                -n_aa $n_aa \
                                >> $DIR/training/pred/pred.t.$t.v.$v.$arch.$count.txt"


                        rm -f $DIR/logs/cmds/train_cmds.t.$t.v.$v.$arch.$count.sh
                        echo "#!/bin/bash" >> $DIR/logs/cmds/train_cmds.t.$t.v.$v.$arch.$count.sh
                        echo $cmd >> $DIR/logs/cmds/train_cmds.t.$t.v.$v.$arch.$count.sh
                        echo "sleep 60" >> $DIR/logs/cmds/train_cmds.t.$t.v.$v.$arch.$count.sh
                        echo "exit 0" >> $DIR/logs/cmds/train_cmds.t.$t.v.$v.$arch.$count.sh

                        rm -f $DIR/logs/error/err.t.$t.v.$v.$arch.$count.txt
                        rm -f $DIR/logs/out/out.t.$t.v.$v.$arch.$count.txt
                        qsub -W group_list=vaccine -A vaccine -N t.$t.v.$v.$arch.$count.log -e $DIR/logs/error/err.t.$t.v.$v.$arch.$count.txt -o $DIR/logs/out/out.t.$t.v.$v.$arch.$count.txt -l nodes=1:ppn=1:thinnode,mem=100gb,walltime=7:00:00:00 $DIR/logs/cmds/train_cmds.t.$t.v.$v.$arch.$count.sh

                        # wait before submitting next job to give it time to compile:
                        sleep 3
                    fi
                fi
            done
        done
    fi
done < $DIR/$hp_file
