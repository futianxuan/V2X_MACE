# AutoDL AMP stability hotfix

This hotfix contains only three Python files and does not overwrite dataset
paths or experiment YAML files. Extract it over the project root, then lower
the experiment learning rate to `0.0002` and restart from scratch.

Changes:

- sensitive multi-head attention operations run in FP32 under AMP;
- PFFA cosine loss and ECST HSIC covariance run in FP32;
- dense detection loss reductions run in FP32;
- autograd anomaly detection is opt-in;
- AMP starts at scale 256 and gradients are clipped to norm 5;
- training fails fast instead of continuing after a non-finite loss.

Run:

```bash
cd /root/autodl-tmp/SCOPE_V2X_MACE_AutoDL
unzip -o /root/autodl-tmp/SCOPE_V2X_MACE_AMP_HOTFIX.zip -d .
sed -i 's/^  lr: 0.002$/  lr: 0.0002/' \
  v2xvit/hypes_yaml/point_pillar_scope.yaml
python -m v2xvit.tools.train \
  --hypes_yaml v2xvit/hypes_yaml/mace_opv2v.yaml \
  --half --amp_init_scale 256 --grad_clip 5
```
