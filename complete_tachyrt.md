run this

torchrun --nproc_per_node=4 train.py   --img 416   --batch 128   --epochs 400   --data /home/contil/umraiz/yolov9/data/15-10-2023_Dataset/data.yaml   --cfg models/deeper-i/bsnet-t.yaml   --device 0,1,2,3   --hyp data/hyps/hyp.scratch.yaml   --workers 16   --noplots   --close-mosaic 100   --optimizer SGD   --min-items 0


then run this for optimized version

torchrun --nproc_per_node=4 train.py   --img 416   --batch 128   --epochs 400   --data /home/contil/umraiz/yolov9/data/15-10-2023_Dataset/data.yaml   --cfg models/deeper-i/bsnet-t-o.yaml   --device 0,1,2,3   --hyp data/hyps/hyp.scratch.yaml   --workers 16   --noplots   --close-mosaic 100   --optimizer SGD   --min-items 0

run all the commands in the file "setup_complete" of this folder

run this for permission problem

chmod +x TACHY-Compiler/compiler/utils/block_4bit.out
chmod +x TACHY-Compiler/compiler/utils/*.out

