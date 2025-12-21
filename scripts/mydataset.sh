export CUDA_VISIBLE_DEVICES=3

DATA_DIR=mydataset/mydataset.csv
LOG_DIR=./exps_mydataset


CTX_LEN=96

for DATASET in 'mydataset'
do
    for MODEL in 'k2vae'
    do

        python run.py --config config/ltsf/${DATASET}/${MODEL}.yaml --seed_everything 0 \
            --data.data_manager.init_args.data_path ${DATA_DIR} \
            --trainer.default_root_dir ${LOG_DIR} \
            --data.data_manager.init_args.freq H \
            --data.data_manager.init_args.multivariate true \
            --data.data_manager.init_args.dataset ${DATASET} \
            --data.data_manager.init_args.context_length ${CTX_LEN} \
            --data.data_manager.init_args.prediction_length 336

    done
done