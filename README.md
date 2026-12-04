# Do the shallow skips of a U-Net earn their place on thin structures?

linga. Five-class semantic segmentation with the labels 0 background, 1 person, 2 car, 3 chair and 4 clock.

## What the notebook investigates

I train a U-Net on a VGG11-BN encoder with ImageNet weights. Its encoder hands skips to the decoder at strides 1, 2, 4, 8 and 16. The question is what is lost when the shallow skips are taken away and nothing else changes, and whether the loss sits in thin parts such as chair legs and limbs. There are three arms:

| Arm | Skips the decoder receives |
|---|---|
| `full` | all five |
| `no_s1s2` | strides 1 and 2 replaced by zeros |
| `no_s1s2s4` | strides 1, 2 and 4 replaced by zeros |

Zero-filling keeps every tensor shape, the parameter count and the initial weights the same in all arms. Each arm is trained with seeds 901, 902 and 903 on the same split, the same batches and the same number of updates, with SGD (Nesterov momentum, polynomial decay) and cross-entropy with ENet class weights. The learning rates are picked by a short validation-only pilot inside the notebook. The model is selected on validation only, the test set is scored once after the selection is on disk, and the Gemini pictures are opened after that. A torchvision DeepLabV3-ResNet50, used without training, gives a sense of scale for person, car and chair.

## Files

| File | What it is |
|---|---|
| `Linga-shallow-skips.ipynb` | the notebook, written for Google Colab |
| `linga_skips.py` | the code cells of the notebook in the same order, as a plain script |
| `requirements.txt` | the packages the code imports |
| `gemini/` | ten pictures generated with Gemini, with `prompts.txt` and `provenance.txt` |
| `Gemini-images.zip` | the same ten pictures in one archive, for upload to Colab |

## Where the data goes

The notebook looks in its working folder (`/content` on Colab) for `RMDS_segmentation_dataset_semA_2026.zip`, or for an extracted folder that contains `annotations.json`. If neither is there, Colab opens an upload dialog. Outside Colab the cell stops with a message that says what to put where. The Gemini pictures are read from a `gemini/` folder or from `Gemini-images.zip` in the same working folder.

## Running it on Colab

1. Open `Linga-shallow-skips.ipynb` in Colab and pick a T4 GPU under Runtime, Change runtime type.
2. Upload the dataset zip and `Gemini-images.zip` to `/content` with the file panel.
3. Choose Run all. The cells run in order from top to bottom and there is nothing to run by hand.
4. When the last cell finishes, the browser downloads `linga_evidence.zip`. Save it before closing the tab, because Colab deletes the working folder when the runtime is recycled.

The expected runtime is printed by the timing cell in the training section, which measures a few training steps on the machine in use and projects the whole session against the budget in the settings. In the saved run on a Tesla T4 it projected 135 min, and the notebook measured 102.5 min from the settings cell to the end.

`START_CLEAN = True` in the settings cell removes outputs of an earlier session before anything runs, so every output comes from the current run. If Colab disconnects part of the way through and the runtime is still alive, set `START_CLEAN = False` and choose Run all again. A saved run is continued or reused only when its stored configuration hash equals the current one, and its per-epoch log is printed again from the saved history.

## Run order inside the notebook

Settings; data (archive, label maps, near-copy screen, split with its checks); a look at the training images; score definitions with hand-checked cases; input pipeline and network; training (timing pilot, learning-rate pilot, the nine runs, learning curves and the flatness table); selection on validation; test tables, paired bootstrap, knockout and the gallery; the facts for the discussion; the pretrained comparator; inference and the Gemini pictures; packing.

## Inference on a new image

After the selection cell and the inference cell have run, call

```python
labels = segment_image("photo.jpg")
```

It uses the checkpoint chosen on validation, applies the EXIF orientation and the evaluation transform, and returns the label map at the size of the photo. It writes `photo-labels.png` (pixel values 0 to 4) and `photo-overlay.png` (the photo beside the coloured prediction with a class legend) to `linga_out/inference/`. A second argument sets another output folder.

## Outputs

Everything is written to `linga_out/`, which the last cell packs into `linga_evidence.zip`.

| File | Content |
|---|---|
| `config.json`, `environment.json` | all settings with their hash; package versions and the GPU name |
| `decoding_checks.json` | category mapping and the checks on the decoded labels |
| `split.json`, `split_table.csv` | image ids of train, validation and test, duplicate groups, clock support; classes per split |
| `eda.json`, `crop_check.csv` | training-split statistics and class weights; clock content of one epoch of crops |
| `architecture.json` | parameter counts and initial weight checksum per arm |
| `timing_projection.json`, `lr_pilot.json` | the measured step time and projected session length; the learning-rate pilot and its choice |
| `runs/<run>/history.json`, `val_confusion.csv` | per-epoch log of a run and its validation confusion matrix at the kept epoch |
| `validation_per_run.csv`, `flatness.csv` | best validation scores per run; late-training change per arm |
| `selection.json`, `selected_model.pt` | the validation choice with the SHA-256 of the checkpoint; the checkpoint itself |
| `runs/<run>/test_confusion.npz`, `test_confusion_sum.csv` | per-image 5 by 5 test confusion matrices and thin-part counts; their sum |
| `test_per_run.csv`, `test_summary.csv` | test scores per run; mean and SD over seeds |
| `bootstrap_vs_full.csv` | paired image bootstrap of each ablated arm against `full` |
| `knockout_confusion.npz`, `knockout_vs_retrained.csv` | test-time knockout of the trained `full` models |
| `gallery_images.csv` | test images shown in the helped and hurt gallery |
| `discussion_facts.json`, `class_facts.csv`, `clock_facts.csv` | the printed facts for the discussion |
| `comparator.json`, `comparator.csv` | scores of the pretrained DeepLabV3 and the gap to my model |
| `inference/` | demonstration output of `segment_image` |
| `gemini/`, `gemini_class_shares.csv` | label maps and overlays of the Gemini pictures; predicted class shares per picture |
| `figures/` | every figure shown in the notebook |

The per-run checkpoints are kept in `linga_checkpoints/` on the runtime and are not part of the zip.
