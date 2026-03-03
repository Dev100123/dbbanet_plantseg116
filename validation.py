from mmseg.apis import init_model
from mmengine.runner import Runner

config_file = 'configs/afno/seg_afno_plantseg115.py'
checkpoint_file = 'work_dirs/seg_afno_plantseg115/iter_120000.pth'

# Initialize model on a single GPU
model = init_model(config_file, checkpoint_file, device='cuda:0')

# Build runner from config
cfg = model.cfg
cfg.load_from = checkpoint_file
cfg.work_dir = './tmp_eval'

runner = Runner.from_cfg(cfg)

# Run validation (single GPU automatically)
metrics = runner.val()

print("Evaluation results:", metrics)
