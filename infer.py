"""
Multi-GPU batched inference for ByT5 OCR post-correction, callable from a notebook.

Data-parallel: one full copy of the model per GPU, each process handles a shard of
the input, writes its predictions to a temp parquet, and the parent merges them
back in original order.

Two entry points:
  * parallel_generate_texts(texts, ...) -> for a raw list/Series with NO ground truth
  * parallel_generate(model_path, dataset_path, ...) -> for a saved HF DatasetDict
Both show a single progress bar driven from the parent process.

Quick examples (run on a FRESH kernel; see _run_parallel's note on CUDA):

    from infer import parallel_generate_texts, parallel_generate, score_predictions

    # 1) correct a dataframe column you have no GT for
    res = parallel_generate_texts(my_df["ocr_text"], model_path="./runs/hmbyt5-ocr-pc",
                                  num_beams=5, max_length=576, batch_size=64)
    my_df = my_df.assign(corrected=res["pred"].values)   # order preserved

    # 2) reproduce a training eval on the validation split
    df = parallel_generate(model_path="./runs/hmbyt5-ocr-pc",
                           dataset_path="./ocr_pc_dataset", split="validation",
                           num_beams=1, max_length=576, batch_size=64)
    print(score_predictions(df["gt"].tolist(), df["pred"].tolist(), df["ocr"].tolist()))
"""

import os
import time
import tempfile

import torch
import torch.multiprocessing as mp
import pandas as pd
from datasets import load_from_disk
from transformers import AutoTokenizer, T5ForConditionalGeneration

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# --------------------------------------------------------------------------- #
# core generation (single device)                                             #
# --------------------------------------------------------------------------- #
def _generate_on_device(model, tokenizer, texts, device, batch_size,
                        max_source_length, gen_kwargs,
                        counter=None, show_progress=False, desc="generating"):
    """Greedy/beam generate over `texts`, length-sorted to minimise padding.

    counter:       optional shared mp.Value, incremented per batch (multi-GPU bar).
    show_progress: render a local tqdm bar (only useful in the main process).
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i].encode("utf-8")))
    preds = [None] * len(texts)

    starts = range(0, len(order), batch_size)
    if show_progress:
        from tqdm.auto import tqdm
        starts = tqdm(list(starts), desc=desc)

    for start in starts:
        sel = order[start:start + batch_size]
        batch = [texts[i] for i in sel]
        enc = tokenizer(
            batch, return_tensors="pt", padding=True,
            truncation=True, max_length=max_source_length,
        ).to(device)
        with torch.inference_mode():
            out = model.generate(**enc, **gen_kwargs)
        for i, dec in zip(sel, tokenizer.batch_decode(out, skip_special_tokens=True)):
            preds[i] = dec
        if counter is not None:
            with counter.get_lock():
                counter.value += len(sel)

    return preds


# --------------------------------------------------------------------------- #
# worker process (one per GPU)                                                 #
# --------------------------------------------------------------------------- #
def _worker(rank, world_size, model_path, input_path, batch_size,
            max_source_length, gen_kwargs, out_dir, counter):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = (
        T5ForConditionalGeneration
        .from_pretrained(model_path, torch_dtype=torch.bfloat16)   # match training bf16
        .to(device)
        .eval()
    )

    df = pd.read_parquet(input_path)            # columns: idx, text
    sub = df.iloc[rank::world_size]             # strided shard: balances long/short docs
    idxs = sub["idx"].tolist()
    texts = sub["text"].tolist()

    preds = _generate_on_device(
        model, tokenizer, texts, device, batch_size,
        max_source_length, gen_kwargs, counter=counter, show_progress=False,
    )

    pd.DataFrame({"idx": idxs, "pred": preds}).to_parquet(
        os.path.join(out_dir, f"shard_{rank}.parquet")
    )


# --------------------------------------------------------------------------- #
# driver: returns predictions aligned to input order                          #
# --------------------------------------------------------------------------- #
def _run_parallel(texts, model_path, num_beams, max_length, batch_size,
                  max_source_length, world_size, show_progress):
    """Spawn one worker per GPU, drive a single progress bar, return preds in order.

    Call on a FRESH kernel: the parent must not have initialised CUDA, because each
    spawned child needs a clean CUDA context. If you've already put a model/tensor
    on the GPU in this kernel, restart it first.
    """
    if torch.cuda.is_initialized():
        raise RuntimeError(
            "CUDA is already initialised in this kernel. Restart it and call this "
            "before putting anything on the GPU."
        )

    texts = list(texts)
    n = len(texts)
    gen_kwargs = {"num_beams": num_beams, "max_length": max_length}

    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = os.path.join(tmp_dir, "inputs.parquet")
        pd.DataFrame({"idx": range(n), "text": texts}).to_parquet(input_path)

        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        procs = []
        for rank in range(world_size):
            p = ctx.Process(
                target=_worker,
                args=(rank, world_size, model_path, input_path, batch_size,
                      max_source_length, gen_kwargs, tmp_dir, counter),
            )
            p.start()
            procs.append(p)

        if show_progress:
            from tqdm.auto import tqdm
            with tqdm(total=n, desc="generating") as bar:
                done = 0
                while any(p.is_alive() for p in procs):
                    cur = counter.value
                    if cur > done:
                        bar.update(cur - done)
                        done = cur
                    time.sleep(0.2)
                cur = counter.value          # final flush after workers exit
                if cur > done:
                    bar.update(cur - done)

        for p in procs:
            p.join()
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"Worker(s) failed with exit code(s) {bad}")

        parts = [pd.read_parquet(os.path.join(tmp_dir, f"shard_{r}.parquet"))
                 for r in range(world_size)]

    merged = pd.concat(parts).sort_values("idx")   # idx == range(n) -> original order
    return merged["pred"].tolist()


# --------------------------------------------------------------------------- #
# public API                                                                  #
# --------------------------------------------------------------------------- #
def parallel_generate_texts(texts, model_path, num_beams=1, max_length=576,
                            batch_size=32, max_source_length=576,
                            world_size=2, show_progress=True):
    """Correct a list/Series of OCR strings (no ground truth needed).

    Returns a dataframe [text, pred] in the SAME order as the input, so you can do
    `df["corrected"] = parallel_generate_texts(df["ocr"], ...)["pred"].values`.
    """
    texts = list(texts)
    preds = _run_parallel(texts, model_path, num_beams, max_length,
                          batch_size, max_source_length, world_size, show_progress)
    return pd.DataFrame({"text": texts, "pred": preds})


def parallel_generate(model_path, dataset_path, split="validation",
                      input_column="ocr", target_column="gt",
                      num_beams=1, max_length=576, batch_size=32,
                      max_source_length=576, world_size=2, show_progress=True):
    """Inference over a saved HF DatasetDict split. Attaches the GT column if present."""
    ds = load_from_disk(dataset_path)[split]
    texts = ds[input_column]
    preds = _run_parallel(texts, model_path, num_beams, max_length,
                          batch_size, max_source_length, world_size, show_progress)

    df = pd.DataFrame({"idx": range(len(ds)), input_column: texts, "pred": preds})
    if target_column in ds.column_names:
        df[target_column] = ds[target_column]
    return df


def single_gpu_generate(model_path, texts_or_dataset, split="validation",
                        input_column="ocr", num_beams=1, max_length=576,
                        batch_size=32, max_source_length=576, device="cuda:0",
                        show_progress=True):
    """One-GPU version for quick checks; safe in an already-warm kernel.

    `texts_or_dataset` may be a list/Series of strings, or a path to a saved
    DatasetDict (in which case `split`/`input_column` are used).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = (T5ForConditionalGeneration
             .from_pretrained(model_path, torch_dtype=torch.bfloat16)
             .to(device).eval())

    if isinstance(texts_or_dataset, str):
        ds = load_from_disk(texts_or_dataset)[split]
        texts = ds[input_column]
    else:
        texts = list(texts_or_dataset)

    preds = _generate_on_device(
        model, tokenizer, texts, torch.device(device), batch_size,
        max_source_length, {"num_beams": num_beams, "max_length": max_length},
        show_progress=show_progress,
    )
    return pd.DataFrame({"text": texts, "pred": preds})


# --------------------------------------------------------------------------- #
# metrics -- mirrors the training script's compute_metrics exactly            #
# --------------------------------------------------------------------------- #
def score_predictions(refs, hyps, ocr=None):
    """Same jiwer ordering, sacrebleu ref format, empty-guard and rounding as training."""
    import jiwer
    import evaluate

    sb = evaluate.load("sacrebleu")
    nz = lambda s: s if s and s.strip() else " "
    refs = [nz(s) for s in refs]
    hyps = [nz(s) for s in hyps]

    m = {
        "cer": jiwer.cer(refs, hyps),                 # (reference, hypothesis)
        "wer": jiwer.wer(refs, hyps),
        "bleu": sb.compute(predictions=hyps, references=[[r] for r in refs])["score"],
    }
    if ocr is not None:
        ocr = [nz(s) for s in ocr]
        m["wer_baseline"] = jiwer.wer(refs, ocr)
        m["cer_baseline"] = jiwer.cer(refs, ocr)
        m["wer_reduction"] = m["wer_baseline"] - m["wer"]
        m["cer_reduction"] = m["cer_baseline"] - m["cer"]
    return {k: round(float(v), 4) for k, v in m.items()}
