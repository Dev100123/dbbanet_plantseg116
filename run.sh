CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/deeplabv3/deeplabv3_r50-d8_4xb4-40k_plantseg115-512x512.py

CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/deeplabv3/deeplabv3_r101-d8_4xb4-40k_plantseg115-512x512.py

CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb4-40k_plantseg115-512x512.py

CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/deeplabv3plus/deeplabv3plus_r101-d8_4xb4-40k_plantseg115-512x512.py

CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/san/san_b16_plantseg115.py

CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/san/san_l14_plantseg115.py

CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/segnext/segnext_mscan-l_1xb16-adamw-40k_plantseg115-512x512.py

##pretraining
#pretrained mscan + DBBANet
CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/afno/afnodbbanet_plantseg115-512x512.py
#pretrained mscan + SegFormer
CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/afno/seg_afno_plantseg115.py

##Custom Training
#Segformer-afno 
CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/afno/segformer_plantseg115-512x512.py
#Segformer-afno encoder + DBBANet
CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/afno/dbbanet_plantseg115.py
#segnext encoder + DBBANet 
CUDA_VISIBLE_DEVICES=0 python tools/train.py  configs/afno/msca_dbbanet.py


python tools/analysis_tools/get_flops.py \
/lustre/home/rchandraghosh/plantseg-latext/configs/afno/seg_afno_plantseg115.py \
--shape 512 512


python tools/analysis_tools/get_flops.py \
/lustre/home/rchandraghosh/plantseg-latext/configs/afno/afnodbbanet_plantseg115-512x512.py \
--shape 512 512











