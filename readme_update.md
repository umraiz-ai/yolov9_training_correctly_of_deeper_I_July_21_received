torchrun --nproc_per_node=4 train.py   --img 640   --batch 8   --epochs 400   --data /home/contil/umraiz/yolov9/data/15-10-2023_Dataset/data.yaml   --cfg models/deeper-i/bsnet-t.yaml   --device 0,1,2,3   --hyp data/hyps/hyp.scratch.yaml   --workers 8   --noplots 






torchrun --nproc_per_node=4 train.py   --img 640   --batch 8   --epochs 400   --data /home/contil/umraiz/yolov9/data/15-10-2023_Dataset/data.yaml   --cfg models/deeper-i/bsnet-t-o.yaml   --device 0,1,2,3   --hyp data/hyps/hyp.optimize.yaml   --workers 8   --noplots

# Validation command with corrected paths
python val.py --img 640 --batch 16 --data /home/contil/umraiz/yolov9/data/15-10-2023_Dataset/data.yaml --weights runs/train/exp20/weights/best.pt 