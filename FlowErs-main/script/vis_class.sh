#!/bin/bash
cd /home/hsb/prj_my/FlowErs
HYDRA_FULL_ERROR=1

model=FlowErs
dataset=MUUFL #Houston2013 #Augsburg, MUUFL

python vis_class.py \
    dataset=$dataset \
    model=$model \
    dataset.img_size=[32,32] \
    model.train.device=cuda:0 \
    model.train.save_dir=/home/data/hsb/checkpoint/LULC/FlowErs/$dataset/

