# V2X-MACE

The PyTorch implementation of **V2X-MACE** presented in *Motion-Aware and
Communication-Efficient Multimodal Fusion for Cooperative Perception*.
V2X-MACE is a heterogeneous vehicle-to-everything (V2X)
cooperative 3D object detection framework that combines vehicle-side camera
observations with roadside or neighboring-agent LiDAR features.

> **Motion-Aware and Communication-Efficient Multimodal Fusion for
> Cooperative Perception**  
> Tianxuan Fu, Guoqiang Mao, Weifa Liang, Zhenhai Zhang, Lili Yue, and Keyin
> Wang

<img width="741" height="214" alt="V2X_MACE" src="https://github.com/user-attachments/assets/b0c8f779-06da-4e21-aa1b-32a4a48f8b0d" />

The figure above shows the upstream V2X-MACE architecture. The complete architecture is presented in the paper.

## Abstract

Vehicle-to-everything (V2X) cooperative perception
extends sensing coverage and alleviates occlusion. However, ac
curate 3D object detection remains challenging in heterogeneous
vehicle–infrastructure environments due to insufficient motion
modeling, temporal feature misalignment, communication redun
dancy, and cross-modal representation differences. To address
these challenges, this paper proposes V2X-MACE, a motion
aware and communication-efficient framework that integrates
vehicle-side camera observations and roadside LiDAR features in
an ego-centric bird’s-eye-view (BEV) representation. To enhance
the perception of dynamic objects, a Motion-Enhanced Mecha
nism (MEM) exploits historical features through motion-guided
alignment and gated temporal aggregation. However, enhanced
feature representations may still be temporally misaligned due
to communication delays. A Predictive Feature-Flow Alignment
(PFFA) module therefore estimates feature displacement from
collaborator history and predicts roadside features at the cur
rent ego timestamp. To reduce communication overhead while
preserving useful information, an Ego-Complementary Sparse
Transmission (ECST) module selects collaborator features based
on their confidence and complementarity to ego observations.
Finally, a Dual-Stage Heterogeneous Feature Fusion (DHFF)
module integrates the selected roadside LiDAR features with
vehicle-side camera BEV features through infrastructure-guided
cross-attention. An additional deformable refinement stage in
corporates neighboring-vehicle features when available and miti
gates residual spatial misalignment. Experiments on DAIR-V2X,
V2XSet, and OPV2V evaluate detection accuracy, robustness to
communication delays and pose uncertainty, and the trade-off
between detection accuracy and communication cost.

**Keywords:** V2X cooperative perception, 3D object detection, motion-aware
perception, spatio-temporal feature alignment, communication-efficient
heterogeneous fusion.

## Highlights

- **Heterogeneous perception:** integrates vehicle-side camera observations and
  roadside LiDAR features in a common ego-centric BEV representation.
- **Motion enhancement:** MEM uses motion-guided deformable sampling and gated
  temporal aggregation to strengthen dynamic-object representations.
- **Temporal alignment:** PFFA estimates displacement from two consecutive
  collaborator feature frames and predicts features at the ego timestamp.
- **Sparse communication:** Ego-Complementary Sparse Transmission (ECST) sends
  task-relevant features and reports the spatial communication rate and
  estimated transmitted bytes.
- **Adaptive fusion:** Dual-Stage Heterogeneous Feature Fusion (DHFF) performs
  infrastructure cross-attention, deformable neighbor refinement, and
  local-global aggregation.

## Method-to-Code

| Component | Implementation | Function |
| --- | --- | --- |
| Camera BEV branch | `CameraBEVEncoder`, `SparseCrossAttentionBlock` | Encodes multi-view camera images and reconstructs BEV features |
| PFFA | `PredictiveFeatureFlowAlignment` | Predicts delayed collaborator features at the current ego timestamp |
| MEM | `GatedMotionUnit` | Performs motion-guided sampling and gated temporal aggregation |
| ECST | `EgoComplementarySparseTransmission` | Selects complementary features for sparse transmission |
| Position embedding | `MetricPositionEmbedding` | Encodes metric agent positions by sensor/agent type |
| DHFF | `DualStageHeterogeneousFeatureFusion` | Fuses infrastructure, ego, and neighboring-agent features |
| Anchored residual | `BaselinePreservingResidualFusion` | Adds a bounded V2X-MACE correction to frozen SCOPE features |

The main integration point is
[`v2xvit/models/point_pillar_scope.py`](v2xvit/models/point_pillar_scope.py), and
the V2X-MACE building blocks are implemented in
[`v2xvit/models/mace_modules.py`](v2xvit/models/mace_modules.py).

## Installation

The code follows the OpenCOOD environment and uses CenterFormer's
multi-scale deformable attention. A Linux system with an NVIDIA GPU, CUDA, and
Python 3.8--3.10 is recommended. Install a CUDA-compatible PyTorch build before
the remaining dependencies.

```bash
# Clone this repository and enter it.
git clone https://github.com/futianxuan/V2X_MACE.git
cd V2X_MACE

# Create and activate an isolated environment.
conda create -n v2x_mace python=3.8 -y
conda activate v2x_mace

# Install PyTorch separately using the command matching your CUDA version.
# See https://pytorch.org/get-started/previous-versions/

# Install spconv matching the PyTorch CUDA runtime, for example:
pip install spconv-cu113

# Install Python dependencies and this repository.
pip install -r requirements.txt
python setup.py develop

# Build the SCOPE and CenterFormer CUDA extensions.
python v2xvit/utils/setup.py build_ext --inplace
pip install -v --no-build-isolation ./centerformer/det3d/models/ops
```

For an AutoDL instance, the repository also provides an automated installer:

```bash
chmod +x deploy/*.sh
bash deploy/install_autodl.sh
```

See [AUTODL_DEPLOY.md](AUTODL_DEPLOY.md) for image selection, installation,
and troubleshooting details.

## Data

The project supports
[OPV2V](https://mobility-lab.seas.ucla.edu/opv2v/),
[V2XSet](https://github.com/ucla-mobility/V2XSet), and
[DAIR-V2X](https://thudair.baai.ac.cn/). Download the datasets from their
official sources and organize each processed dataset with the split directories
expected by OpenCOOD/SCOPE, for example:

```text
datasets/
├── OPV2V/
│   ├── train/
│   ├── validate/
│   └── test/
├── V2XSet/
│   ├── train/
│   ├── validate/
│   └── test/
└── DAIR-V2X/
    ├── train/
    ├── validate/
    └── test/
```

Set `root_dir` and `validate_dir` in the selected YAML file to your actual data
locations. Camera input is non-strict by default: compatible images enable the
camera branch, while samples without images fall back to ego LiDAR. Run the
dataset audit before training to confirm which modalities and histories are
actually available:

```bash
python tools/audit_mace_data.py --hypes_yaml v2xvit/hypes_yaml/mace_opv2v.yaml
```

## Getting Started

### Configuration

Dataset-specific configurations are provided in:

- `v2xvit/hypes_yaml/mace_opv2v.yaml`
- `v2xvit/hypes_yaml/mace_v2xset.yaml`
- `v2xvit/hypes_yaml/mace_dair_v2x.yaml`
- `v2xvit/hypes_yaml/mace_scope_anchor_opv2v.yaml`

All proposed components can be independently enabled or disabled under
`model.args.mace.ablation`, including `pffa`, `mem`, `ecst`,
`exclusive_supervision`, `neighbor_refinement`, and `local_global`.

### Train

Train V2X-MACE with the standard entry point:

```bash
python -m v2xvit.tools.train \
  --hypes_yaml v2xvit/hypes_yaml/mace_opv2v.yaml
```
Resume an interrupted experiment with:

```bash
python -m v2xvit.tools.train \
  --hypes_yaml v2xvit/hypes_yaml/mace_opv2v.yaml \
  --model_dir v2xvit/logs/<RUN_DIRECTORY>
```

### Evaluate

Evaluate a saved checkpoint with:

```bash
python -m v2xvit.tools.inference \
  --model_dir v2xvit/logs/<RUN_DIRECTORY> \
  --eval_epoch <EPOCH> \
  --fusion_method intermediate_with_comm
```

The evaluation reports detection AP, spatial communication rate, and estimated
transmitted bytes. Use `--comm_thre` to sweep the communication threshold:

```bash
python -m v2xvit.tools.inference \
  --model_dir v2xvit/logs/<RUN_DIRECTORY> \
  --eval_epoch <EPOCH> \
  --fusion_method intermediate_with_comm \
  --comm_thre 0.01
```

### Visualize

```bash
python -m v2xvit.tools.inference_with_visualization \
  --model_dir v2xvit/logs/<RUN_DIRECTORY> \
  --eval_epoch <EPOCH>
```
Use `inference_with_visualization_3d.py` when 3D visualization is required.

## Project Structure

```text
.
├── centerformer/                 # Deformable-attention dependency
├── deploy/                       # AutoDL install, preflight, and run scripts
├── tools/                        # Audits, checkpoint checks, and smoke tests
├── v2xvit/
│   ├── data_utils/               # Dataset loading and preprocessing
│   ├── hypes_yaml/               # SCOPE and V2X-MACE experiment configs
│   ├── loss/                     # Detection and auxiliary objectives
│   ├── models/                   # SCOPE, V2X-MACE, and fusion modules
│   └── tools/                    # Training, inference, and visualization
└── README.md                     # Detailed paper-to-code notes
```

## Results

The paper reports the following 3D object detection results. DAIR-V2X is
evaluated on its validation set, while V2XSet and OPV2V are evaluated on their
test sets. Unless otherwise stated, Gaussian pose perturbations use standard
deviations of 0.2 m for position and 0.2 degrees for yaw.

Pretrained checkpoints and download links will be added after public release.

## Citation

If this repository is useful in your research, please cite the V2X-MACE
manuscript. Update the entry below with the final venue, year, volume, and page
information after publication:

```bibtex
@article{fu2026v2xmace,
  author  = {Fu, Tianxuan and Mao, Guoqiang and Liang, Weifa and Zhang, Zhenhai and Yue, Lili and Wang, Keyin},
  title   = {Motion-Aware and Communication-Efficient Multimodal Fusion for Cooperative Perception},
  journal = {Manuscript},
  year    = {2026}
}
```

## Acknowledgement

This project is developed on top of
[SCOPE](https://github.com/starfdu1418/SCOPE),
[OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD),
[V2XSet](https://github.com/ucla-mobility/V2XSet),
[OPV2V](https://mobility-lab.seas.ucla.edu/opv2v/),
[OpenCDA](https://github.com/ucla-mobility/OpenCDA),
[Where2comm](https://github.com/MediaBrain-SJTU/Where2comm), and
[CenterFormer](https://github.com/TuSimple/centerformer). We thank their
authors for releasing the datasets and codebases.

