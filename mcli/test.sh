export S3_CHECKPOINT_PATH=s3://orby-osu-va/verl-checkpoints/subtask_sft/sft_experiment_10_Qwen-2.5-VL-7B_e_rm_combined_sft_half_34k_data_epoch_1_batch_size_128_lr_1e-5/global_step_264/

if [[ "$S3_CHECKPOINT_PATH" == s3://* ]]; then
  echo "Downloading checkpoint from $S3_CHECKPOINT_PATH"
fi
