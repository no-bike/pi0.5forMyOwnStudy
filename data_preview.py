from openpi.training.data_loader import create_data_loader
import numpy as np
from train_config import build_train_config

def read_one_batch(train_config):
    loader = create_data_loader(train_config, num_batches=1, skip_norm_stats=True)
    batch = next(iter(loader))
    return batch

def validate_batch(batch, train_config):
    observation, actions = batch
    expected_shape = (
        train_config.batch_size,
        train_config.model.action_horizon,
        train_config.model.action_dim,
    )
    if actions.shape != expected_shape:
        raise ValueError(f"动作形状应为 {expected_shape}，实际为 {actions.shape}")
    
    expected_state_shape = (
        train_config.batch_size,
        train_config.model.action_dim,
    )
    if observation.state.shape != expected_state_shape:
        raise ValueError(
            f"状态形状应为 {expected_state_shape}，实际为 {observation.state.shape}"
        )    

    for name, values in {
        "state": observation.state,
        "actions": actions,
    }.items():
        if not np.isfinite(np.asarray(values)).all():
            raise ValueError(f"{name} 包含NaN或无穷大值，请检查数据集和归一化统计量。")
    
def main():
    config = build_train_config()
    batch = read_one_batch(config)
    validate_batch(batch, config)
    print("数据预览成功，所有检查通过。")

if __name__ == "__main__":
    main()