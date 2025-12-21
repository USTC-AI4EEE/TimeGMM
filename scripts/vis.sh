export CUDA_VISIBLE_DEVICES=1

DATA_DIR=./datasets
LOG_DIR=./exps_main


CTX_LEN=96

for DATASET in 'ettm2'
do
    for MODEL in 'k2vae'
    do

        python run.py --config config/ltsf/${DATASET}/${MODEL}.yaml --seed_everything 0 \
            --data.data_manager.init_args.path ${DATA_DIR} \
            --model.load_from_ckpt exps_main/ettm2_k2VAEModel_CTX96_PRED336_seed1/ckpt/epoch=40-val_CRPS=0.114384.ckpt \
            --model.forecaster.no_training true \
            --trainer.default_root_dir ${LOG_DIR} \
            --data.data_manager.init_args.split_val true \
            --data.data_manager.init_args.dataset ${DATASET} \
            --data.data_manager.init_args.context_length ${CTX_LEN} \
            --data.data_manager.init_args.prediction_length 336

    done
done