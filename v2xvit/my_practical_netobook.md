$$SCOPE

## test with pretrain model
  contain config.yaml and net_epoch_34.pth
  put them into 
  should change follow context:
  config.yaml:v2xvit/logs/scope
  1.root_dir: /root/autodl-tmp/OpenCOOD/opv2v_data_dumping/train1/train
  2.validate_dir: /root/autodl-tmp/OpenCOOD/opv2v_data_dumping/validate
  if you want to test model under localize error, you should change:
  1. loc_err: true
  
  
  
## command line to test with pretrain mode
   current path:SCOPE.which contain v2xvit
   command for test:
 python v2xvit/tools/inference.py --model_dir v2xvit/logs/scope --eval_epoch 34  
   note:can not use --model_dir v2xvit/logs/scope/config.yaml
   
   
## Data sequence visualization
V2X-ViT中的where2comm复现
训练模型指令
 python opencood/tools/train.py --hypes_yaml opencood/hypes_yaml/point_pillar_where2comm.yaml --half
测试模型指令
