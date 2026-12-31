# ViT3D video classification

This guide downloads UCF101, prepares its official split 1, sets up the Python environment, and runs training and test evaluation. Run repository commands from the project root.

## 1. Choose a dataset

- **[UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/)** is the recommended starting point: 13,320 video clips in 101 action classes, with three published train/test splits. The preparation script below uses split 1.
- **[HMDB51](https://serre.lab.brown.edu/hmdb51.html)** is smaller: 6,849 clips in 51 classes and three official splits. Put its clips into the same `train/`, `val/`, and `test/` folder layout described below to use this pipeline. Its official page lists CC BY 4.0.
- **[Kinetics](https://github.com/cvdfoundation/kinetics-dataset)** offers 400, 600, and 700 class versions and is much larger. It may require fetching clips from source URLs and more storage and compute.

UCF101 and Kinetics include clips sourced from YouTube. Check each dataset's current terms before redistributing videos, and cite the dataset paper in research.

## 2. Download and prepare UCF101

UCF101's video archive is about 6.5 GB; allow additional space for extraction and training data. The official download page provides the [video archive](https://www.crcv.ucf.edu/data/UCF101/UCF101.rar) and [recognition train/test lists](https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip).

Run these commands from the repository root. The comments describe what each
command does:

```bash
# Install tools to extract the UCF101 RAR archive and split-list ZIP archive.
sudo apt update
sudo apt install -y unrar

# Create a folder to keep the downloaded archives and extracted files.
mkdir -p data/download

# Download the UCF101 video archive (about 6.5 GB).
wget -O data/download/UCF101.rar \
  https://www.crcv.ucf.edu/data/UCF101/UCF101.rar

# Download the official train/test split lists.
wget -O data/download/UCF101TrainTestSplits-RecognitionTask.zip \
  https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip

# Extract the videos; this should create data/download/UCF-101/.
unrar x -o+ data/download/UCF101.rar data/download/

# Extract trainlist01.txt and testlist01.txt into data/download/.
unzip -o data/download/UCF101TrainTestSplits-RecognitionTask.zip -d data/download/

# Confirm the video folder and official split files were extracted.
find data/download -type d -name UCF-101
find data/download -type f \( -name trainlist01.txt -o -name testlist01.txt \)
```

If `unrar` is unavailable on your Ubuntu release, download the two files from the official page in a browser and extract the RAR with a compatible archive utility. The extracted layout must contain `data/download/UCF-101/` and `data/download/ucfTrainTestlist/` with `trainlist01.txt` and `testlist01.txt`.

Create the training, validation, and test folders:

```bash
# Build the train/validation/test folders using official split 1.
python vit_3d/prepare_ucf101.py data/download data/ucf101
```

This keeps the official split 1 test videos for final evaluation. It sets aside 10% of official training videos for validation. The output is:

```text
data/ucf101/
  train/ClassName/*.avi
  val/ClassName/*.avi
  test/ClassName/*.avi
```

The preparation script hard-links files when possible and copies them when not. Keep the `train/`, `val/`, and `test/` class folder names consistent when arranging another dataset. Supported video extensions are AVI, MP4, MOV, MKV, and WebM.

## 3. Set up the Conda environment

Run these commands from the repository root. Training and test evaluation use
the host Conda environment; Docker is used later for inference only.

```bash
# Activate the Conda environment used for video model training and evaluation.
conda activate vit

# Install the pinned project dependencies and CUDA 12.1 PyTorch wheels.
python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu121

# Confirm dependency versions and whether the host can access CUDA.
python -c "import torch, torchvision, av, flask; print('torch', torch.__version__); print('torchvision', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('PyAV', av.__version__); print('Flask', flask.__version__)"
```

## 4. Train and test on the host

```bash
# Train from the prepared train/validation folders and save the best checkpoint.
python -m vit_3d.train --data data/ucf101 --epochs 20 --batch-size 4 --workers 4

# Evaluate that checkpoint on the separate official test split.
python -m vit_3d.test --data data/ucf101
```

Training samples 16 frames per clip and resizes them to 112×112. It saves the
checkpoint with the highest validation accuracy to
`vit_3d/checkpoints/ucf101_vit3d.pt`. Reduce `--batch-size` to 1 or 2 if GPU
memory is limited. The test script reports overall and per-class accuracy.

## 5. Run the Flask video API behind Nginx

The Flask API provides `GET /health` and `POST /predict` for video uploads. It
loads the saved checkpoint, samples frames using the training configuration,
and returns the predicted action and confidence. The two-GPU Docker inference
stack, request examples, and response format are documented in
[INFERENCE_API.md](INFERENCE_API.md). Docker does not run training or test
evaluation.

## Notes

The loader decodes each complete clip before choosing 16 evenly spaced frames. That is suitable for the short UCF101 and HMDB51 clips. For long videos, prepare shorter clips or switch to a seek-based decoder to avoid decoding the whole file. This small ViT3D is a starter baseline trained from scratch; expect lower accuracy than models initialized from large-scale video pretraining.
