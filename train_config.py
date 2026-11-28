from openpi.training import config
from dataclasses import replace
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
def build_train_config(
        exp_name:str = "lora_smoke_01",
        batch_size:int = 1,
        num_train_steps:int = 2,
        resume:bool = False
):
    base = config.get_config("pi05_libero")
    model =  build_lora_model_config(base.model)
    return replace(
        base,
        model=model,
        freeze_filter = model.get_freeze_filter(),
        ema_decay = None,
        batch_size = batch_size, 
        num_train_steps = num_train_steps, 
        exp_name = exp_name,
        wandb_enabled = False,
        log_interval = 1, #多少步打印一次loss
        assets_base_dir=str(PROJECT_DIR / "assets"),
        checkpoint_base_dir=str(PROJECT_DIR / "checkpoints"),
        resume = resume
    )

def build_lora_model_config(base_model):
    return replace(
        base_model,
        paligemma_variant = "gemma_2b_lora",
        action_expert_variant = "gemma_300m_lora",
    )

