# Seq2Seq

This is my attempt at recreating the seq2seq paper by Sutskever et al. I learned the core concepts of RNNs and LSTMs as I went along, and while I was considering using the LSTMs I wrote myself for this training pipeline, I decided to study LSTMs on my own and use PyTorch's optimized `nn.LSTM` module for training the model (in order to get the best out of both worlds).

It's a smaller version of the paper's model. I use 2 LSTM layers with 512 hidden units where the paper has 4 layers with 1000. I also don't reverse the source sentence, and I pick the most likely word at each step instead of using beam search.

## What this does

I'm translating German sentences to English using a sequence-to-sequence model. The idea is pretty simple. I have an encoder that reads the German sentence and squeezes it into one fixed-size state, then a decoder that starts from that state and spits out English words one by one. I trained it on part of the WMT19 dataset, which has tons of German-English sentence pairs. Classic seq2seq stuff.

## Quick Start

You need Python 3.10 or newer. If you want to skip straight to testing translations, you can use my [pre-trained model](https://huggingface.co/sumitdotml/seq2seq-de-en) (well, it's not that great since it was trained on a subset of the WMT19 dataset, but it's a good starting point):

```bash
# 1. Create and activate virtual environment
# Option a: Using uv (recommended)
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Option b: Using standard Python
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
uv pip install -r requirements.txt
# Or use regular pip: pip install -r requirements.txt

# 3. Download pre-trained model (one-time setup)
python -m scripts.download_pretrained

# 4. Start translating!
python -m scripts.inference --interactive
```

I trained the model on 2M sentence pairs, so expect some basic to slightly unexpected translations and some `<UNK>` tokens for words not in the 30k German / 25k English vocabularies. Punctuation stays attached to words, so "Hallo," and "Hallo" count as two different words.

## Preparing and Training the Model

First, set up your environment:

```bash
# 1. Create and activate virtual environment
# Option a: Using uv (recommended)
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Option b: Using standard Python
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
uv pip install -r requirements.txt
# Or use regular pip: pip install -r requirements.txt

# Alternative: Install in editable mode
uv pip install -e .
# Or: pip install -e .
```

Then run the data preparation to download and process the WMT19 dataset:

```bash
python -m scripts.data_preparation
```

This takes a while because it downloads a big dataset and processes it. I only keep pairs where both sentences have 3 to 80 words, to make training easier.

After preparing your data, you need to build tokenizers that match your dataset. The repo doesn't include any tokenizer files. The ones that `download_pretrained` puts in `data/` were built for my 2M dataset and only fit my pre-trained model. Building your own replaces them, and training replaces `checkpoints/best_model.pt`, so keep a copy if you still want to use mine.

```bash
python -m scripts.build_tokenizers
```

The tokenizers build their vocabularies from the actual words in your training data. If you use a different dataset but keep the old tokenizers, more of your words turn into `<UNK>` and some vocabulary slots go to words your data never uses.

Currently, the tokenization builds separate vocabularies for German (max 30k words) and English (max 25k words) from the actual training pairs, which is not a lot. I picked these sizes for my dataset of 2M pairs (the original WMT19 dataset has 35M).

If you have compute that you can rely on, you could train on the full WMT19 dataset by:
- setting `use_full_dataset=True` in [data_preparation.py](scripts/data_preparation.py)
- tweaking the hyperparameters in [train.py](scripts/train.py)
- updating the DE-EN vocabulary sizes in [build_tokenizers.py](scripts/build_tokenizers.py)

Once you confirm the tokenization is done, start training:

```bash
python -m scripts.train
```

Training could take several hours depending on your hardware. I set it up to work with CUDA if you have a GPU, MPS if you're on a Mac with Apple Silicon, or just CPU if that's all you've got.

You can watch the training progress in real-time. I print out loss values and save plots showing how well it's learning. The model gets saved to `checkpoints/best_model.pt` whenever the validation loss improves.

My own run took 5 epochs on a Mac mini. The log shows 30,749 batches per epoch at 64 pairs each, so about 1.97M of the 2M pairs were left after filtering. Training loss went from 4.09 to 3.18 and validation loss from 4.19 to 3.85 ([end of the log](assets/trained_on_2M_dataset_mps.jpeg), [loss plot](training_plots/final_training_results.png)). The repo logs training and validation loss only, and has no BLEU code or score.

> Note: The encoder doesn't see quite the same input in training and in inference, which probably makes the translations worse. Nothing in this repo measures by how much.
>
> - Inference adds `<END>` to the German sentence, but training doesn't. The embedding of that token never got trained, so the last thing the encoder reads is a random vector.
> - In training, shorter sentences are padded to the longest one in the batch, and the encoder reads the padding too. In inference there is no padding.

Once you are done training, run the demo:

```bash
python -m scripts.inference
```

### Translating Your Own Sentences

To translate a single sentence:

```bash
python -m scripts.inference --sentence "Guten Morgen!" --verbose
```

The `--verbose` flag also prints the token IDs that go into the model and the ones that come out.

There's also an interactive mode:

```bash
python -m scripts.inference --interactive
```

This starts an interactive session where you can type German sentences and get English translations in real-time.

## Running the tests

The tests use tiny models and made-up sentences, so they don't need the dataset or the pre-trained model.

```bash
uv pip install pytest
python -m pytest
```

## Why I built this

I wanted to do a whole end-to-end project in terms of building the architecture of the model, downloading the dataset, creating a proper data loader and actually training the whole thing and seeing outcomes. And this was the perfect project for me to do all of it. A very fun project for learners like myself.
