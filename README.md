<div align="center">
  <h2>EXIST: Explicit-Guided Spatiotemporal Supervision<br>for EEG Emotion Recognition</h2>
  <h3>ICLR 2027</h3>
  <strong>Mingzhi Wang</strong>, Zhiwen Huang, Liling Li, Zhenxi Song, Zhiguo Zhang, Jia Wan<sup>✉</sup>
  <br>
  Harbin Institute of Technology, Shenzhen, China
  <br>
  <sup>✉</sup> Corresponding author
  <br><br>
  <a href="https://arxiv.org/abs/2612.34412"><img src="https://img.shields.io/badge/arXiv-2612.34412-B31B1B?logo=arxiv" alt="arXiv 2612.34412"></a>
  <a href="https://arxiv.org/pdf/2612.34412"><img src="https://img.shields.io/badge/ICLR%202027-Paper-425AA5" alt="ICLR 2027 paper"></a>
  <a href="https://arxiv.org/html/2612.34412v1"><img src="https://img.shields.io/badge/Read-HTML-087F73" alt="Read the paper in HTML"></a>
  <a href="exist/model.py"><img src="https://img.shields.io/badge/Code-PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch implementation"></a>
</div>

This repository contains the official PyTorch implementation of **EXIST**. Audio and video guide the teacher during training. The student learns which EEG electrodes and time windows matter for emotion recognition, then predicts the speaker’s emotion from **five seconds of EEG alone**.

<p align="center">
  <img src="assets/motivation.png" width="100%" alt="Figure 1. EAV accuracy by modality and a comparison of conventional distillation with EXIST.">
</p>

## 🆕 Updates

- 🎉 **EXIST has been accepted at ICLR 2027!**
- **December 2026** · The [paper](https://arxiv.org/abs/2612.34412) and code for EAV and PME4 are available.

## Install Dependencies

We tested EXIST with Python 3.10. The tests run on CPU without downloading either dataset.

```bash
git clone https://github.com/MingzhiWang618/EXIST.git
cd EXIST
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

## How to Run

### 1. Datasets

- **EAV** · [Zenodo](https://zenodo.org/records/13799131) · [Request access](https://forms.gle/QvFY7EAwXgsnv9bcA) · [Dataset documentation](https://github.com/nubcico/EAV)<br>
  EEG, audio and video from 42 speakers across five emotions. The authors require approval before download.
- **PME4** · [Figshare](https://figshare.com/articles/dataset/PME4_Emotion_Recognition_with_Audio_Video_EEG_and_EMG/18737924) · [DOI](https://doi.org/10.6084/m9.figshare.18737924) · [Dataset documentation](https://github.com/jinchen1036/PME4-Emotion-Recognition/blob/main/PME4_dataset.md)<br>
  EXIST uses EEG and audio from 11 speakers expressing happiness, anger, fear and sadness.

### 2. Prepare the data

Run the commands for your dataset from the repository root. Use `--check` to verify the input files before processing. To try one subject first, append `--subjects 1` to the check and processing commands. Rerun without it to prepare all subjects. The scripts reuse completed files.

<details>
<summary><b>EAV</b> · Prepare EEG, audio and video</summary>

Unzip `EAV_raw.zip` so that `data/EAV/` contains `subject1/` through `subject42/`. Install [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Unix-Installation) and its [models](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Model-acquisition). Replace the example path below with the path to your `FeatureExtraction` executable.

```bash
python -m pip install -r requirements-eav.txt
OPENFACE=/path/to/OpenFace/build/bin/FeatureExtraction
python -m exist.prepare_eav --source data/EAV --check
python -m exist.prepare_eav --source data/EAV --root data/EAV_features --openface "$OPENFACE"
```

[prepare_eav.py](exist/prepare_eav.py) matches speaking trials across modalities and saves aligned five-second examples. Use the output directory `data/EAV_features` as the training root.

</details>

<details>
<summary><b>PME4</b> · Prepare EEG and audio</summary>

Place `PME4_dataset_configs.csv` in `data/PME4/` and extract `s01.zip` through `s11.zip` there. Keep the WAV files and the distributed `*_processed_eeg_1kHz.npy` files.

```bash
python -m pip install opensmile==2.6.0
python -m exist.preprocess --dataset pme4 --root data/PME4 --profile paper --check
python -m exist.preprocess --dataset pme4 --root data/PME4 --profile paper
```

[preprocess.py](exist/preprocess.py) selects the four target emotions and saves audio descriptors under `data/PME4/extracted/`. Use the directory containing the CSV, `data/PME4`, as the training root. Keep the same `--profile` for preparation and training.

</details>

<details>
<summary><b>Optional</b> · Export model inputs as NumPy files</summary>

Training computes the EEG inputs automatically. To inspect them separately, run [export_features.py](exist/export_features.py) after preparing all subjects for your dataset.

```bash
python -m exist.export_features --dataset eav  --root data/EAV_features --profile paper
python -m exist.export_features --dataset pme4 --root data/PME4        --profile paper
```

The script writes `train.npz`, `val.npz` and `test.npz` to `features/<dataset>/paper/split-original/`.

</details>

### 3. Train EXIST

Set `--root` to your prepared dataset directory. Run either command to train the teacher, freeze its best validation checkpoint and distill its attention into the EEG student.

```bash
python -m exist.train --dataset eav  --root data/EAV_features --profile paper
python -m exist.train --dataset pme4 --root data/PME4        --profile paper
```

Use `--stage teacher` and `--stage student` to run the two stages separately. Keep the same dataset, profile and output directory for both stages. Each run saves `teacher.pt`, `student.pt` and `metrics.json` under `runs/`.

The examples use the paper configuration with a fixed subject partition. Omitting `--profile` selects the original implementation.

### 4. EEG-only inference

Evaluate the student on held-out subjects or supply your own five-second EEG trials. The checkpoint includes the training normalization statistics.

```bash
CKPT=runs/eav/paper/split-original/seed-2024/student.pt
python -m exist.evaluate --checkpoint "$CKPT" --root data/EAV_features
python -m exist.evaluate --checkpoint "$CKPT" --eeg trials.npy
```

Use a numeric NumPy array shaped `[channels, samples]` or `[trials, channels, samples]`. Each EAV trial has 30 channels × 500 samples at 100 Hz. Each PME4 trial has 8 channels × 5,000 samples at 1 kHz. Use the same channel order and units as in training.

## 🎈 EXIST Framework

![Figure 2. The guided teacher and EEG-only student in EXIST.](assets/framework.png)

**Figure 2.** The teacher uses audio and video on EAV and audio alone on PME4. The [student](exist/model.py) learns two attention distributions from the teacher through the [distillation losses](exist/losses.py).

![Figure 3. Spatial and temporal attention in the EXIST teacher and student.](assets/distillation.png)

**Figure 3.** EXIST transfers two complementary patterns of attention.

- **Cortical Dependency Distillation (CDD)** teaches the student which electrodes to attend to. The teacher adds a score for each key electrode before applying a row-wise softmax.
- **Emotional Dynamics Distillation (EDD)** teaches the student how to weight five one-second EEG windows when predicting emotion.

## 📊 Evaluation Results

### EEG-only emotion recognition

[Tables 1 and 2](https://arxiv.org/pdf/2612.34412#page=7) report cross-subject accuracy and weighted F1 on EAV and PME4. The final row in each table shows EXIST.

![Table 1. Comparison with EEG-only methods. EXIST achieves 41.49% accuracy and 40.04% weighted F1 on EAV, and 31.03% accuracy and 29.93% weighted F1 on PME4.](assets/table1.png)

![Table 2. Comparison with knowledge distillation methods. The paper reports accuracy gains of 2.77 points on EAV and 3.27 points on PME4 over the student without distillation.](assets/table2.png)

<details>
<summary><b>Tables 3–5 · Ablations and teacher guidance</b></summary>

<p align="center">
  <img src="assets/table3.png" width="46%" align="top" alt="Table 3. Contributions of CDD and EDD on EAV.">
  <img src="assets/table4.png" width="52%" align="top" alt="Table 4. Effect of the teacher and distillation target on EAV.">
</p>

![Table 5. Effect of explicit guidance on the EEG teacher on EAV and PME4.](assets/table5.png)

</details>

### Hyperparameter sensitivity

![Figure 4. EAV accuracy and weighted F1 as the loss weights and attention temperature vary.](assets/sensitivity.png)

**Figure 4.** On EAV, the highest accuracy in each sweep occurs at a CDD weight of 2.0, an EDD weight of 0.1 and an attention temperature of 0.1.

### What does the student learn?

![Figure 5a. Scalp maps for five emotions before and after CDD.](assets/electrodes.png)

**Figure 5a.** Each column shows one emotion. The top row shows electrode attention without distillation. The bottom row shows how it changes with CDD.

![Figure 5b. Window attention without distillation and with EDD.](assets/windows.png)

**Figure 5b.** Without distillation, the five windows receive nearly equal weights. With EDD, the weights vary by emotion and time. The two panels use different vertical scales.

## 🤗 Citation

If you use EXIST in your research, please cite our [ICLR 2027 paper](https://arxiv.org/abs/2612.34412).

```bibtex
@inproceedings{wang2027exist,
  title     = {{EXIST}: Explicit-Guided Spatiotemporal Supervision for {EEG} Emotion Recognition},
  author    = {Wang, Mingzhi and Huang, Zhiwen and Li, Liling and Song, Zhenxi and Zhang, Zhiguo and Wan, Jia},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.34412}
}
```

## Acknowledgement

We thank the participants and creators of [EAV](https://github.com/nubcico/EAV) and [PME4](https://github.com/jinchen1036/PME4-Emotion-Recognition), and the developers of [openSMILE](https://github.com/audeering/opensmile-python) and [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace).
