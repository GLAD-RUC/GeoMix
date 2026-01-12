model='GeoMix'

declare -a DatasetArray=("CALiSol")
# declare -a DatasetArray=("CALiSol" "DiffMixData")
declare -a LayerArray=("4")
declare -a GILArray=("3")
declare -a EncoderArray=("EGNN")
# declare -a EncoderArray=("EGNN" "TFN")

for encoder in "${EncoderArray[@]}"; do
for dataset in "${DatasetArray[@]}"; do
for layer in "${LayerArray[@]}"; do
for gil_layer in "${GILArray[@]}"; do
python ./main.py \
    --model $model \
    --encoder $encoder \
    --exp_name $model'_'$encoder'_'$dataset \
    --dataset $dataset \
    --epochs 501 \
    --batch_size 128 \
    --seed 42 \
    --max_samples 100000 \
    --learning_rate 5e-5 \
    --num_conv_layer $layer \
    --num_gil_layer $gil_layer \
    --num_mlp_layer 3 \
    --num_atten_layer 3 \
    --num_atten_head 4 \
    --graph_hidden_dim 64 \
    --weight_decay 1e-12 \
    --device "cuda" \
    --if_salt_embd "True" \
    --wandb "False"
done
done
done
done