"""
PageXML OCR pipeline with true stage/OCR/upload pipelining.

Designed for big-iron + slow remote storage (e.g. davfs2 Nextcloud mount):
  - One ProcessPoolExecutor for OCR (CPU-bound), Tesseract loaded once per worker
  - One ThreadPoolExecutor for network I/O at low concurrency (davfs2-friendly)
  - Each file flows stage -> OCR -> upload independently via future callbacks,
    so the slowest stage is always running flat-out
  - Bounded in-flight count keeps disk/RAM use predictable
  - Scratch defaults to /dev/shm (tmpfs) when available
  - Atomic writes everywhere (.tmp + os.replace)

Use from Jupyter:
    from ocr_pipeline import run_pipeline, gather_processed_stems
    errors = run_pipeline(todo, ...)
"""

import os
import shutil
import tempfile
import threading
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import tesserocr
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

from ocrd_models.ocrd_page import parse, to_xml
from ocrd_models.ocrd_page_generateds import TextEquivType


# ---------------------------------------------------------------------------
# Worker side (subprocess)
# ---------------------------------------------------------------------------

_worker_api = None


def _init_worker(tessdata_path: str, model_name: str) -> None:
    global _worker_api
    _worker_api = tesserocr.PyTessBaseAPI(
        path=tessdata_path,
        lang=model_name,
        psm=tesserocr.PSM.RAW_LINE,
    )


def _ocr_local_pagexml(args):
    """OCR one PageXML using fully local paths. Never raises."""
    local_xml_in, local_image, local_xml_out = args
    try:
        pcgts = parse(local_xml_in, silence=True)
        page = pcgts.get_Page()

        with Image.open(local_image) as im:
            image = im.convert("RGB")

        for region in page.get_AllRegions(classes=["Text"]):
            for line in region.get_TextLine():
                line.set_TextEquiv([])

                coords_string = line.get_Coords().points
                polygon = [
                    (int(x), int(y))
                    for x, y in (pt.split(",") for pt in coords_string.split())
                ]
                if not polygon:
                    continue

                xs, ys = zip(*polygon)
                left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
                bbox = image.crop((left, top, right, bottom))

                shifted = [(x - left, y - top) for x, y in polygon]
                mask = Image.new("L", bbox.size, 0)
                ImageDraw.Draw(mask).polygon(shifted, outline=255, fill=255)
                white_bg = Image.new("RGB", bbox.size, (255, 255, 255))
                line_image = Image.composite(bbox, white_bg, mask)

                _worker_api.SetImage(line_image)
                text = _worker_api.GetUTF8Text().strip()
                conf = _worker_api.MeanTextConf() / 100.0

                if text:
                    line.add_TextEquiv(TextEquivType(Unicode=text, conf=conf))

        tmp = local_xml_out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(to_xml(pcgts))
        os.replace(tmp, local_xml_out)
        return ("ok", local_xml_in, None)
    except Exception:
        return ("err", local_xml_in, traceback.format_exc())


# ---------------------------------------------------------------------------
# Driver-side helpers
# ---------------------------------------------------------------------------


def _image_path_from_xml(local_xml: str, remote_image_base: str) -> str:
    pcgts = parse(local_xml, silence=True)
    rel = pcgts.get_Page().get_imageFilename()
    return os.path.join(remote_image_base, rel)


def _stage_one(remote_xml: str, image_base_fn, in_dir: str):
    """Pull one XML + image from the mount to local scratch.

    image_base_fn(rel_image_path) -> absolute base dir to resolve it against.
    """
    try:
        stem = Path(remote_xml).stem
        local_xml = os.path.join(in_dir, stem + ".xml")
        shutil.copyfile(remote_xml, local_xml)

        pcgts = parse(local_xml, silence=True)
        rel_image = pcgts.get_Page().get_imageFilename()
        base = image_base_fn(rel_image)
        remote_image = os.path.join(base, rel_image)

        if not os.path.exists(remote_image):
            return None, f"Image not found: {remote_image}"

        ext = os.path.splitext(remote_image)[1] or ".img"
        local_image = os.path.join(in_dir, stem + ext)
        shutil.copyfile(remote_image, local_image)
        return (local_xml, local_image, stem), None
    except Exception:
        return None, traceback.format_exc()


def _upload_one(local_xml_out: str, remote_xml_out: str) -> None:
    os.makedirs(os.path.dirname(remote_xml_out), exist_ok=True)
    tmp = remote_xml_out + ".tmp"
    shutil.copyfile(local_xml_out, tmp)
    os.replace(tmp, remote_xml_out)


def _existing_output_is_valid(path: str, min_size: int = 200) -> bool:
    try:
        return os.path.getsize(path) >= min_size
    except OSError:
        return False


def gather_processed_stems(output_root: str) -> set:
    """Walk the output tree and return stems of files that look complete."""
    if not os.path.exists(output_root):
        return set()
    stems = set()
    candidates = []
    for root, _, files in os.walk(output_root):
        for f in files:
            if f.endswith(".xml"):
                candidates.append(os.path.join(root, f))
    for path in tqdm(candidates, desc="Validating existing outputs", unit=" file"):
        if _existing_output_is_valid(path):
            stems.add(Path(path).stem)
    return stems


# ---------------------------------------------------------------------------
# Streaming pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    xml_files,
    remote_output_root: str,
    image_base_fn,
    tessdata_path: str,
    model_name: str,
    *,
    ocr_workers: int = 100,
    io_workers: int = 5,
    max_in_flight: int = 500,
    scratch_root: str | None = None,
    output_subdir_fn=None,
):
    """
    Stream files through a stage -> OCR -> upload pipeline.

    image_base_fn(rel_image_path) -> absolute base dir for that image.
    Lets callers route by extension (e.g. .png -> preprocessed root,
    .jpg -> original root). For a single fixed root, pass:
        image_base_fn=lambda _: "/path/to/root"

    Parameters that matter on big-iron:
      ocr_workers   -- one Tesseract per worker; ~100 is good for a 120-core box
      io_workers    -- threads talking to the mount; keep ~5
      max_in_flight -- caps simultaneous in-flight files (disk + RAM bound)
      scratch_root  -- defaults to /dev/shm/ocr_<rand> (tmpfs, fast)

    output_subdir_fn(xml_path) -> str picks the per-file subdir under
    remote_output_root. Default preserves the parent-dir layout (year, etc.).
    """
    if not xml_files:
        print("Nothing to do.")
        return []

    if output_subdir_fn is None:
        output_subdir_fn = lambda p: Path(p).parent.name

    # Default scratch on tmpfs for zero local-disk I/O
    if scratch_root is None:
        base = "/dev/shm" if os.path.isdir("/dev/shm") else None
        scratch_root = tempfile.mkdtemp(prefix="ocr_", dir=base)
    else:
        os.makedirs(scratch_root, exist_ok=True)
    print(f"Scratch: {scratch_root}")

    os.makedirs(remote_output_root, exist_ok=True)

    total = len(xml_files)
    errors = []
    errors_lock = threading.Lock()
    state_lock = threading.Lock()
    completed_count = [0]
    completed_evt = threading.Event()
    in_flight = threading.Semaphore(max_in_flight)
    pools = {"ocr": None, "dl": None, "ul": None}
    shutting_down = threading.Event()

    pbar = tqdm(total=total, desc="OCR pipeline", unit=" file")

    # Pre-build per-file descriptors (avoids closure-capture pitfalls)
    items = []
    for source in xml_files:
        stem = Path(source).stem
        item_dir = os.path.join(scratch_root, stem)
        items.append({
            "source": source,
            "stem": stem,
            "item_dir": item_dir,
            "local_out": os.path.join(item_dir, "_out.xml"),
            "remote_out": os.path.join(
                remote_output_root, output_subdir_fn(source), stem + ".xml"
            ),
        })

    def mark_done(item, error_kind=None, error_msg=None):
        if error_kind:
            with errors_lock:
                errors.append((item["source"], f"[{error_kind}] {error_msg}"))
        shutil.rmtree(item["item_dir"], ignore_errors=True)
        with state_lock:
            completed_count[0] += 1
            pbar.update(1)
            if completed_count[0] >= total:
                completed_evt.set()
        in_flight.release()

    def submit_safe(pool_key, fn, *args):
        """Submit to a pool, returning None if pool is shutting down."""
        if shutting_down.is_set():
            return None
        try:
            return pools[pool_key].submit(fn, *args)
        except RuntimeError:
            return None

    def stage_callback(item):
        def cb(fut):
            try:
                result, err = fut.result()
            except Exception:
                mark_done(item, "stage", traceback.format_exc())
                return
            if err or result is None:
                mark_done(item, "stage", err or "unknown")
                return
            local_xml, local_image, _ = result
            ocr_fut = submit_safe(
                "ocr", _ocr_local_pagexml,
                (local_xml, local_image, item["local_out"]),
            )
            if ocr_fut is None:
                mark_done(item, "stage", "pool shutdown before OCR submit")
                return
            ocr_fut.add_done_callback(ocr_callback(item))
        return cb

    def ocr_callback(item):
        def cb(fut):
            try:
                status, _, tb = fut.result()
            except Exception:
                mark_done(item, "ocr", traceback.format_exc())
                return
            if status != "ok":
                mark_done(item, "ocr", tb)
                return
            up_fut = submit_safe("ul", _upload_one, item["local_out"], item["remote_out"])
            if up_fut is None:
                mark_done(item, "ocr", "pool shutdown before upload submit")
                return
            up_fut.add_done_callback(upload_callback(item))
        return cb

    def upload_callback(item):
        def cb(fut):
            try:
                fut.result()
                mark_done(item)
            except Exception:
                mark_done(item, "upload", traceback.format_exc())
        return cb

    try:
        with ProcessPoolExecutor(
            max_workers=ocr_workers,
            initializer=_init_worker,
            initargs=(tessdata_path, model_name),
        ) as ocr_pool, ThreadPoolExecutor(
            max_workers=io_workers, thread_name_prefix="dl"
        ) as dl_pool, ThreadPoolExecutor(
            max_workers=max(2, io_workers // 2), thread_name_prefix="ul"
        ) as ul_pool:
            pools["ocr"] = ocr_pool
            pools["dl"] = dl_pool
            pools["ul"] = ul_pool

            # Feed the pipeline. in_flight semaphore provides backpressure.
            for item in items:
                in_flight.acquire()
                if shutting_down.is_set():
                    in_flight.release()
                    break
                os.makedirs(item["item_dir"], exist_ok=True)
                stage_fut = dl_pool.submit(
                    _stage_one, item["source"], image_base_fn, item["item_dir"]
                )
                stage_fut.add_done_callback(stage_callback(item))

            # Block here until every file has reached a terminal state
            completed_evt.wait()
    except KeyboardInterrupt:
        shutting_down.set()
        print("\nInterrupted; shutting down pools (in-flight work will finish)...")
        raise
    finally:
        pbar.close()
        shutil.rmtree(scratch_root, ignore_errors=True)

    if errors:
        print(f"\n{len(errors)} error(s). First 10:")
        for src, e in errors[:10]:
            print(f"\n--- {src} ---\n{e[:500]}")
    else:
        print("All files processed successfully.")
    return errors
