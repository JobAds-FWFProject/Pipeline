import queue

import torch
import torch.multiprocessing as mp
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_model_and_tokenizer(model_dir, tokenizer_dir, device, dtype="float32"):
    """Load model from `model_dir` and tokenizer from `tokenizer_dir`, onto `device`.

    The model checkpoint was saved without a tokenizer, so the two come from
    different sources. Adjust the from_pretrained calls if your real loading
    differs (custom config, trust_remote_code, local_files_only, etc.).
    """
    torch_dtype = _DTYPES[dtype]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, torch_dtype=torch_dtype
    ).to(device)
    model.eval()
    return model, tokenizer


def _infer(model, tokenizer, device, items, batch_size, max_length, progress_cb=None):
    """Run inference over `items` = list of (global_idx, text).

    Returns list of (global_idx, prediction). `items` is assumed already
    length-sorted so each batch pads to a similar length. After each batch,
    `progress_cb(n_done_in_batch)` is called if provided (no tqdm drawn here).
    """
    out = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch_texts = [t for _, t in chunk]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            preds = torch.argmax(torch.softmax(logits, dim=1), dim=1).tolist()
        out.extend((idx, p) for (idx, _), p in zip(chunk, preds))
        if progress_cb is not None:
            progress_cb(len(chunk))
    return out


def _worker(rank, model_dir, tokenizer_dir, items, batch_size, dtype, max_length,
            result_q, progress_q):
    """Entry point for each per-GPU subprocess. Reports progress over progress_q."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    model, tokenizer = load_model_and_tokenizer(model_dir, tokenizer_dir, device, dtype)
    res = _infer(
        model, tokenizer, device, items, batch_size, max_length,
        progress_cb=lambda inc: progress_q.put(inc),
    )
    result_q.put(res)


def classify_texts(texts, model_dir, tokenizer_dir, batch_size=64,
                   dtype="float32", max_length=512):
    """Classify a list of strings. Returns predictions in the SAME order as input.

    - Multiple GPUs  -> one subprocess per GPU (spawn), shards round-robin,
                        ONE shared progress bar drawn in this process.
    - One GPU / CPU  -> runs inline in this process with one progress bar.
    """
    n = len(texts)
    if n == 0:
        return []

    # Length-sort so batches pad to similar lengths (free throughput win).
    order = sorted(range(n), key=lambda i: len(texts[i]))
    n_gpus = torch.cuda.device_count()

    if n_gpus <= 1:
        device = torch.device("cuda:0" if n_gpus == 1 else "cpu")
        model, tokenizer = load_model_and_tokenizer(model_dir, tokenizer_dir, device, dtype)
        items = [(i, texts[i]) for i in order]
        with tqdm(total=n, desc="Classifying") as pbar:
            collected = dict(
                _infer(model, tokenizer, device, items, batch_size, max_length,
                       progress_cb=lambda inc: pbar.update(inc))
            )
    else:
        # Round-robin over the length-sorted order: each shard gets a similar
        # mix of short/long texts, so GPUs finish at roughly the same time,
        # while staying internally length-sorted for efficient padding.
        shards = [order[r::n_gpus] for r in range(n_gpus)]
        ctx = mp.get_context("spawn")
        result_q = ctx.Queue()
        progress_q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_worker,
                args=(
                    r,
                    model_dir,
                    tokenizer_dir,
                    [(i, texts[i]) for i in shards[r]],
                    batch_size,
                    dtype,
                    max_length,
                    result_q,
                    progress_q,
                ),
            )
            for r in range(n_gpus)
        ]
        for p in procs:
            p.start()

        # ONE bar in the main process, fed by all workers' progress increments.
        done = 0
        with tqdm(total=n, desc=f"Classifying ({n_gpus} GPUs)") as pbar:
            while done < n:
                try:
                    inc = progress_q.get(timeout=1.0)
                    pbar.update(inc)
                    done += inc
                except queue.Empty:
                    # No progress for a second: bail out only if every worker has
                    # already exited (e.g. crashed), otherwise keep waiting.
                    if all(not p.is_alive() for p in procs):
                        break

        # Collect results. Drain BEFORE joining (a full pipe would block a
        # child's .put()). Timeout + liveness guard so a crashed worker can't
        # hang us forever.
        collected = {}
        received = 0
        while received < n_gpus:
            try:
                collected.update(dict(result_q.get(timeout=5.0)))
                received += 1
            except queue.Empty:
                if all(not p.is_alive() for p in procs):
                    break
        for p in procs:
            p.join()
        if received < n_gpus:
            raise RuntimeError(
                f"Only {received}/{n_gpus} GPU workers returned results; a worker "
                "likely crashed (check for CUDA OOM or model/tokenizer load errors)."
            )

    return [collected[i] for i in range(n)]  # back in input order


def classify_dataframe(df, model_dir, tokenizer_dir, batch_size=64, min_chars=20,
                       dtype="float32", max_length=512):
    """Add a `prediction` column to `df`.

    Rows with an extraction error are dropped; rows whose text is <= min_chars
    default to prediction 0 and are not sent to the model.
    """
    df = df[df["error"].isna()].copy()
    df["prediction"] = 0
    mask = df["text"].str.len() > min_chars
    texts = df.loc[mask, "text"].tolist()
    if texts:
        df.loc[mask, "prediction"] = classify_texts(
            texts, model_dir, tokenizer_dir,
            batch_size=batch_size, dtype=dtype, max_length=max_length
        )
    return df


if __name__ == "__main__":
    # This module is meant to be imported, not run directly. The guard exists so
    # that spawned children importing this file don't execute driver code.
    print("Import this module, e.g.:  from gpu_classify import classify_dataframe")
