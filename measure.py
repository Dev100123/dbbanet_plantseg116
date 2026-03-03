from mmseg.apis import init_model
from mmengine.analysis import get_model_complexity_info

config_file = 'configs/afno/seg_afno_plantseg115.py'

# No checkpoint
model = init_model(config_file, checkpoint=None, device='cpu')
model.eval()

input_shape = (3, 512, 512)  

analysis = get_model_complexity_info(model, input_shape)

print('==============================')
print(f"Input shape: {input_shape}")
print(f"Total Params: {analysis['params']}")
print(f"FLOPs: {analysis['flops']}")
print('==============================')