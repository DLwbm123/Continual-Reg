# SAMCL four-task quick reproduction on RTX PRO 5000

On 22 November 2026 a single training GPU completed 4,000 outer steps in 8,179.8 seconds. Starting from seed 42, the model ran 1,000 steps on each of OASIS, CTCT, NLST and MRCT in that order. Batch size was 4, replay capacity 200, learning rate 0.0001, MER beta 0.25 and adaptive SAM rho 0.05. A second GPU helped calibrate execution speed before training. FP32 channels-last convolution inputs passed the first-update check and reduced aggregate step times. The 40,000-step cost estimate exceeded the 24-hour limit, so this run used the established quick budget.

| Final independent reload | Result |
|---|---:|
| OASIS Dice | 0.586051 |
| CTCT Dice | 0.317883 |
| NLST RMS TRE, mm | 7.402321 |
| MRCT Dice | 0.488788 |

The four-task reload passed absolute tolerances of 0.0001 Dice and 0.001 mm TRE. The corrected NLST protocol evaluates landmarks on the native 3 mm grid. The split check covered 969 images, 2,877 assets and 12,678 registration pairs. The results directory contains the stage matrix, aggregate independent evaluations, calibration, training summary and verification report.

## Runtime assembly

Use a dedicated data-disk directory as JOB_HOME. Copy this directory's admin and code subdirectories there. Under code/src/Continual-Reg, install the Continual-Reg source at 0b63d5bb06ff2db1bbada50fdbbc2a100bfef3db and apply the native_v4.patch from reproduction/samcl_fast/supplements/registration_metrics_20260909/runtime in this repository. Place src/deep_kit/cfgs/base.yml from deep_kit revision 96b738debb1166be85381157bcb634f4bbce0329 at code/src/deep_kit/src/deep_kit/cfgs/base.yml.

The observed environment used Python 3.12, PyTorch 2.7.1+cu128, NumPy 1.26.4, SciPy 1.14.1, nibabel 5.3.2, pandas 2.2.3, OmegaConf 2.3.0 and MONAI 1.3.0. For Python 3.12, the project-local copy of MONAI used its existing import_module call in load_submodules and omitted the redundant removed FileFinder.find_module call. The runner also imports einops, scikit-image, scikit-learn, matplotlib and rich.

Supply the four licensed datasets under data/staging with the release subdirectories OASIS/OASIS, AbdomenCTCT/AbdomenCTCT, NLST2023/NLST and AbdomenMRCT/AbdomenMRCT. Keep their imagesTr, labelsTr, masksTr and keypointsTr directories where applicable. The preprocessing tool derives the splits and targets. In a fresh run directory, create data/processed, data/reports, cache and runs/20261122_01. Set JOB_HOME and PYTHON_BIN, write the original start epoch to admin/start_epoch, and create admin/upload.ok once the inputs are ready. Invoke bash admin/job.sh under GNU timeout with the remaining 24-hour allowance and a termination margin. For independent repeats the calibration selects an execution layout and budget from measured speed. The realized choices for this run are in results/calibration.json.

The portable launcher requires explicit storage paths and exits if staging and checkpoints exceed the storage allowance. The recorded run retained all staged inputs. An export for inference contains the model state and resolved configuration. The full training checkpoint also contains replay examples and remains in private storage.
