python 0_generate_outputs.py \
    --planner_model_path /root/autodl-fs/lumos_maths_plan_onetime \
    --executor_model_path /root/autodl-fs/lumos_maths_ground_onetime \
    --plan_data_path /root/EXPERIMENT.ThoughtAlign/dataset/lumos_maths_plan_train.jsonl \
    --ground_data_path /root/EXPERIMENT.ThoughtAlign/dataset/lumos_maths_ground_train.jsonl \
    --output_path ./dataset/train_outputs.jsonl \
    --max_examples 3000

# 收集的模型隐藏状态
python 0_collect_plan_ground_states.py \
    --planner_model_path /root/autodl-fs/lumos_maths_plan_onetime \
    --executor_model_path /root/autodl-fs/lumos_maths_ground_onetime \
    --generated_data_path ./dataset/train_outputs.jsonl \
    --output_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --max_examples 3000

python 1_calculate_mi_subtasks.py \
    --states_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --output_dir /root/EXPERIMENT.ThoughtAlign/output_mi

python 1_calculate_mi_all_pairs.py \
    --states_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --output_dir /root/EXPERIMENT.ThoughtAlign/output_mi

python 1_plot_nmi_heatmap.py \
    --csv_path /root/EXPERIMENT.ThoughtAlign/output_mi/mi_matrix_7x7.csv \
    --full

python 2_calculate_subtask_pmi.py \
    --states_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --output_dir /root/EXPERIMENT.ThoughtAlign/output_pmi \
    --mode train \
    --model_path /root/EXPERIMENT.ThoughtAlign/output_pmi/lmi_model.pt \
    --N_dims 16 \
    --validation_split 0.5 \
    --epochs 300

python 2_calculate_subtask_pmi.py \
    --states_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --output_dir /root/EXPERIMENT.ThoughtAlign/output_pmi \
    --mode inference \
    --model_path /root/EXPERIMENT.ThoughtAlign/output_pmi/lmi_model.pt


python 2_experiment_corruption.py \
    --planner_model_path /root/autodl-fs/lumos_maths_plan_onetime \
    --executor_model_path /root/autodl-fs/lumos_maths_ground_onetime \
    --lmi_model_path /root/EXPERIMENT.ThoughtAlign/output_pmi/lmi_model.pt \
    --states_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --data_path ./dataset/train_outputs.jsonl


python 3_analyze_test_pmi.py \
    --planner_model_path /root/autodl-fs/lumos_maths_plan_onetime \
    --executor_model_path /root/autodl-fs/lumos_maths_ground_onetime \
    --lmi_model_path /root/EXPERIMENT.ThoughtAlign/output_pmi/lmi_model.pt \
    --states_dir /root/EXPERIMENT.ThoughtAlign/output_states \
    --test_data_path test.jsonl