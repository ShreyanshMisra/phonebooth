"""Stage and validate the uploader's tar, an existing directory, or an R2 object."""

import os
import shutil
import tarfile
import tempfile
from contextlib import closing
from pathlib import Path

import boto3
from botocore.config import Config
from dotenv import load_dotenv
from phonebooth.io import FILES, verify


def extract(stream, dest):
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for item in archive:
            if item.name not in FILES:
                continue
            target = dest / item.name
            if not item.isfile() or target.exists():
                raise ValueError(item.name)
            with archive.extractfile(item) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out, 1024**2)


def remote():
    keys = ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"]
    missing = [k for k in keys if not os.getenv(k)]
    if missing:
        raise SystemExit("No local bundle. Missing " + ", ".join(missing))
    account, key, secret = map(os.environ.get, keys)
    client = boto3.client(
        "s3",
        region_name="auto",
        endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        config=Config(signature_version="s3v4"),
    )
    return client.get_object(
        Bucket=os.getenv("R2_BUCKET", "bdb-2027-private"),
        Key=os.getenv("R2_KEY", "bdb2027_parquet.tar"),
    )["Body"]


def main():
    load_dotenv(".env")
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    if all((raw / f).exists() for f in FILES):
        print(verify(raw))
        return
    source = Path(os.getenv("BDB_SOURCE", "data/bdb2027_parquet"))
    if not source.exists() and not os.getenv("BDB_SOURCE"):
        source = source.with_suffix(".tar")
    with tempfile.TemporaryDirectory(dir=raw.parent) as tmp:
        stage = Path(tmp)
        if source.is_dir():
            for f in FILES:
                shutil.copyfile(source / f, stage / f)
        else:
            with closing(
                source.open("rb")
                if source.exists() or os.getenv("BDB_SOURCE")
                else remote()
            ) as stream:
                extract(stream, stage)
        print(verify(stage))
        for f in FILES:
            (stage / f).replace(raw / f)


if __name__ == "__main__":
    main()
