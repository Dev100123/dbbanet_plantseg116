# from mmseg.apis import init_model, inference_model
# import torch
# import numpy as np
# import cv2
# import os
# from glob import glob

# torch.set_num_threads(1)

# config_file = '/lustre/home/rchandraghosh/plantseg-latext/configs/afno/afnodbbanet_plantseg115-512x512.py'
# checkpoint_file = '/lustre/home/rchandraghosh/plantseg-latext/work_dirs/afnodbbanet_plantseg115-512x512/iter_110000.pth'

# input_folder = '/lustre/home/rchandraghosh/plantseg-latext/data/plantseg115/images/test/'
# output_folder = '/lustre/home/rchandraghosh/plantseg-latext/predictions_DBBANET/'

# os.makedirs(output_folder, exist_ok=True)

# model = init_model(config_file, checkpoint_file, device='cuda:0')

# classes = model.dataset_meta['classes']
# palette = model.dataset_meta['palette'] 

# image_paths = []
# for ext in ['*.jpg', '*.png', '*.jpeg']:
#     image_paths.extend(glob(os.path.join(input_folder, ext)))

# print(f'Found {len(image_paths)} images')

# for img_path in image_paths:
#     print(f'Processing: {img_path}')

#     image = cv2.imread(img_path)

#     result = inference_model(model, img_path)
#     pred = result.pred_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)

#     # Create color mask using full 116 palette
#     color_mask = np.zeros_like(image)

#     for class_id in np.unique(pred):
#         if class_id < len(palette):
#             color_mask[pred == class_id] = palette[class_id]

#     # Blend
#     overlay = cv2.addWeighted(image, 0.7, color_mask, 0.3, 0)

#     # Add class names present (excluding background 0)
#     y_offset = 40
#     for class_id in np.unique(pred):
#         if class_id == 0:
#             continue
#         label = classes[class_id]
#         cv2.putText(
#             overlay,
#             label,
#             (20, y_offset),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.8,
#             (0, 255, 255),
#             2,
#             cv2.LINE_AA
#         )
#         y_offset += 30

#     filename = os.path.basename(img_path)
#     name, _ = os.path.splitext(filename)
#     save_path = os.path.join(output_folder, name + '_overlay.png')

#     cv2.imwrite(save_path, overlay)

# print("All overlay images saved.")



from mmseg.apis import init_model, inference_model
import torch
import numpy as np
import cv2
import os
from glob import glob

torch.set_num_threads(1)

config_file = '/lustre/home/rchandraghosh/plantseg-latext/configs/segnext/segnext_mscan-l_1xb16-adamw-40k_plantseg115-512x512.py'
checkpoint_file = '/lustre/home/rchandraghosh/plantseg-latext/work_dirs/segnext_mscan-l_1xb16-adamw-40k_plantseg115-512x512/iter_40000.pth'

input_folder = '/lustre/home/rchandraghosh/plantseg-latext/data/plantseg115/images/test/'
output_folder = '/lustre/home/rchandraghosh/plantseg-latext/predictions_segnext/'

os.makedirs(output_folder, exist_ok=True)

model = init_model(
    config_file,
    checkpoint_file,
    device='cuda:0'
)

# Get all images (modify extensions if needed)
image_paths = glob(os.path.join(input_folder, '*.*'))

print(f'Found {len(image_paths)} images')

for img_path in image_paths:
    print(f'Processing: {img_path}')

    result = inference_model(model, img_path)
    pred = result.pred_sem_seg.data
    pred = pred.squeeze(0).cpu().numpy().astype(np.uint8)

    # Create output filename
    filename = os.path.basename(img_path)
    name, _ = os.path.splitext(filename)
    save_path = os.path.join(output_folder, name + '_prediction.png')

    cv2.imwrite(save_path, pred)

print('All predictions saved.')



# from mmseg.apis import init_model, inference_model
# import torch
# import numpy as np
# import cv2

# torch.set_num_threads(1)

# config_file = '/lustre/home/rchandraghosh/plantseg-latext/configs/afno/seg_afno_plantseg115.py'
# checkpoint_file = '/lustre/home/rchandraghosh/plantseg-latext/work_dirs/seg_afno_plantseg115/iter_40000.pth'
# img = '/lustre/home/rchandraghosh/plantseg-latext/data/plantseg115/images/test/apple_black_rot_143.jpg'

# model = init_model(
#     config_file,
#     checkpoint_file,
#     device='cuda:0'   
# )
# result = inference_model(model, img)
# pred = result.pred_sem_seg.data
# pred = pred.squeeze(0).cpu().numpy().astype(np.uint8)
# cv2.imwrite('prediction_ids.png', pred)
# print('Saved prediction_ids.png')
# print('Class ID → Class name')
# for i, name in enumerate(model.dataset_meta['classes']):
#     print(f'{i}: {name}')

# print('Classes present in image:', np.unique(pred))
