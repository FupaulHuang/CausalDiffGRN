"""
download_cigs.py

Download and organize raw data from the CIGS database
(https://cigs.iomicscloud.com/).

Usage:
    python data/download_cigs.py \\
        --organism human \\
        --data_types scrna,chipseq,tf_annotations \\
        --output_dir data/raw/

API key can be set via the CIGS_API_KEY environment variable or --api_key flag.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

CIGS_BASE_URL = "https://cigs.iomicscloud.com"

# Mapping from data_type string → CIGS API endpoint path
# TODO: Update these endpoints after consulting the CIGS API documentation
# at https://cigs.iomicscloud.com/api/docs
ENDPOINT_MAP = {
    "scrna":           "/api/v1/datasets/scrna",
    "bulk":            "/api/v1/datasets/bulk",
    "chipseq":         "/api/v1/datasets/chipseq",
    "tf_annotations":  "/api/v1/annotations/tf",
}


class CIGSClient:
    """
    Minimal HTTP client for the CIGS REST API.

    Authentication uses a Bearer token passed in the Authorization header.
    Rate limiting: CIGS enforces a limit of 60 requests/minute; this client
    automatically sleeps between requests to avoid 429 errors.
    """

    def __init__(self, api_key: str, base_url: str = CIGS_BASE_URL):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        })
        self._last_request_time: float = 0.0
        self._min_interval: float = 1.0   # 1 second between requests

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()

    def get(self, endpoint: str, params: Optional[dict] = None) -> dict:
        """Issue a GET request and return the JSON response."""
        self._rate_limit()
        url = f"{self.base_url}{endpoint}"
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def download_file(self, url: str, dest_path: Path, chunk_size: int = 8192) -> None:
        """Stream-download a file to disk with progress bar."""
        self._rate_limit()
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if dest_path.exists():
            logger.info(f"Skipping (already exists): {dest_path.name}")
            return

        with self.session.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(dest_path, "wb") as f, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=dest_path.name,
                leave=False,
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    pbar.update(len(chunk))

        logger.info(f"Downloaded: {dest_path}")


def download_scrna(
    client: CIGSClient,
    organism: str,
    cell_types: list[str],
    output_dir: Path,
) -> list[Path]:
    """
    Download scRNA-seq expression matrices from CIGS.

    Returns list of downloaded file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = ENDPOINT_MAP["scrna"]

    params: dict = {"organism": organism, "format": "h5ad"}
    if "all" not in cell_types:
        params["cell_types"] = ",".join(cell_types)

    logger.info(f"Fetching scRNA-seq dataset list for organism={organism}...")
    try:
        response = client.get(endpoint, params=params)
    except requests.HTTPError as e:
        logger.error(f"Failed to fetch scRNA-seq list: {e}")
        logger.info(
            "Please check the CIGS API documentation at "
            f"{CIGS_BASE_URL}/api/docs for correct endpoint paths."
        )
        return []

    datasets = response.get("datasets", [])
    logger.info(f"Found {len(datasets)} scRNA-seq dataset(s).")

    paths = []
    for ds in datasets:
        ds_id = ds.get("id", "unknown")
        download_url = ds.get("download_url")
        if not download_url:
            logger.warning(f"No download_url for dataset {ds_id}; skipping.")
            continue
        dest = output_dir / f"human_scrna_{ds_id}.h5ad"
        client.download_file(download_url, dest)
        paths.append(dest)

    return paths


def download_chipseq(
    client: CIGSClient,
    organism: str,
    output_dir: Path,
) -> list[Path]:
    """Download ChIP-seq peak BED files from CIGS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = ENDPOINT_MAP["chipseq"]

    logger.info(f"Fetching ChIP-seq dataset list for organism={organism}...")
    try:
        response = client.get(endpoint, params={"organism": organism})
    except requests.HTTPError as e:
        logger.error(f"Failed to fetch ChIP-seq list: {e}")
        return []

    datasets = response.get("datasets", [])
    logger.info(f"Found {len(datasets)} ChIP-seq dataset(s).")

    paths = []
    for ds in datasets:
        tf_name = ds.get("tf_name", "unknown_tf")
        download_url = ds.get("download_url")
        if not download_url:
            continue
        dest = output_dir / f"{organism}_{tf_name}_chipseq.bed"
        client.download_file(download_url, dest)
        paths.append(dest)

    return paths


def download_tf_annotations(
    client: CIGSClient,
    organism: str,
    output_dir: Path,
) -> list[Path]:
    """Download TF annotation tables from CIGS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = ENDPOINT_MAP["tf_annotations"]

    logger.info(f"Fetching TF annotations for organism={organism}...")
    try:
        response = client.get(endpoint, params={"organism": organism})
    except requests.HTTPError as e:
        logger.error(f"Failed to fetch TF annotations: {e}")
        return []

    paths = []

    # TF list
    tf_list_url = response.get("tf_list_url")
    if tf_list_url:
        dest = output_dir / f"{organism}_tf_list.tsv"
        client.download_file(tf_list_url, dest)
        paths.append(dest)

    # TF–target pairs
    tf_target_url = response.get("tf_target_pairs_url")
    if tf_target_url:
        dest = output_dir / f"{organism}_tf_target_pairs.tsv"
        client.download_file(tf_target_url, dest)
        paths.append(dest)

    return paths


def write_registry(output_dir: Path, downloaded: dict) -> None:
    """Write a JSON registry of all downloaded files."""
    registry_path = output_dir / "metadata" / "dataset_registry.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    with open(registry_path, "w") as f:
        json.dump(downloaded, f, indent=2, default=str)
    logger.info(f"Registry written to {registry_path}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download data from the CIGS database.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--organism", default="human", choices=["human", "mouse"])
    parser.add_argument(
        "--data_types",
        default="scrna,tf_annotations",
        help="Comma-separated list of data types to download. "
             "Choices: scrna, bulk, chipseq, tf_annotations",
    )
    parser.add_argument(
        "--cell_types",
        default="all",
        help="Comma-separated cell types to filter, or 'all'.",
    )
    parser.add_argument("--output_dir", default="data/raw/")
    parser.add_argument(
        "--api_key",
        default=None,
        help="CIGS API key. Falls back to CIGS_API_KEY environment variable.",
    )
    args = parser.parse_args()

    # Resolve API key
    api_key = args.api_key or os.environ.get("CIGS_API_KEY")
    if not api_key:
        raise ValueError(
            "CIGS API key not provided. Set --api_key or export CIGS_API_KEY=<your_key>."
        )

    output_dir = Path(args.output_dir)
    data_types = [t.strip() for t in args.data_types.split(",")]
    cell_types = [c.strip() for c in args.cell_types.split(",")]

    client = CIGSClient(api_key=api_key)
    downloaded: dict[str, list[str]] = {}

    if "scrna" in data_types:
        paths = download_scrna(client, args.organism, cell_types, output_dir / "scrna")
        downloaded["scrna"] = [str(p) for p in paths]

    if "chipseq" in data_types:
        paths = download_chipseq(client, args.organism, output_dir / "chipseq")
        downloaded["chipseq"] = [str(p) for p in paths]

    if "tf_annotations" in data_types:
        paths = download_tf_annotations(client, args.organism, output_dir / "tf_annotations")
        downloaded["tf_annotations"] = [str(p) for p in paths]

    write_registry(output_dir, downloaded)
    logger.info("Download complete.")


if __name__ == "__main__":
    main()
