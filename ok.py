from mmseg.apis import inference_model
import numpy as np

img_path = "data/plantseg115/images/test/some_known_positive.png"
result = inference_model(model, img_path)

seg = result.pred_sem_seg.data.cpu().numpy()
print("Unique labels:", np.unique(seg))
