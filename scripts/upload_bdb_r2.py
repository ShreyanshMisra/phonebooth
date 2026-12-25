import os
import glob
import tarfile
import duckdb
import boto3
from botocore.config import Config

# --- 1. CONFIGURE THESE ---
CSV_DIR = "data/nfl-big-data-bowl-2027"
OUT_DIR = "data/bdb2027_parquet"
TAR_PATH = "data/bdb2027_parquet.tar"

ACCOUNT_ID = os.environ.get("R2_ACCOUNT_ID", "YOUR_ACCOUNT_ID")
ACCESS_KEY_ID = os.environ.get("R2_ACCESS_KEY_ID", "YOUR_ACCESS_KEY_ID")
SECRET_ACCESS_KEY = os.environ.get("R2_SECRET_ACCESS_KEY", "YOUR_SECRET_ACCESS_KEY")
BUCKET_NAME = "bdb-2027-private"  # <-- Change if your R2 bucket has a different name
OBJECT_KEY = "bdb2027_parquet.tar"
EXPIRES_IN_SECONDS = 86400  # 24 hours

# --- 2. CONVERT CSVs -> PARQUET (ZSTD) ---
os.makedirs(OUT_DIR, exist_ok=True)
csv_files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))
assert csv_files, f"No CSV files found in {CSV_DIR}"

con = duckdb.connect()
for csv_path in csv_files:
    name = os.path.splitext(os.path.basename(csv_path))[0]
    pq_path = os.path.join(OUT_DIR, f"{name}.parquet")
    print(f"Converting {name}.csv -> {name}.parquet ...")
    con.execute(f"""
        COPY (
            SELECT * FROM read_csv_auto('{csv_path}', sample_size=-1, ignore_errors=false)
        ) TO '{pq_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

# --- 3. BUNDLE INTO A SINGLE TAR ---
print(f"Bundling into {TAR_PATH} ...")
with tarfile.open(TAR_PATH, "w") as tar:
    for pq_path in sorted(glob.glob(os.path.join(OUT_DIR, "*.parquet"))):
        tar.add(pq_path, arcname=os.path.basename(pq_path))

size_mb = os.path.getsize(TAR_PATH) / (1024 * 1024)
print(f"Bundle ready: {size_mb:.1f} MB")

# --- 4. UPLOAD TO PRIVATE R2 & GENERATE PRESIGNED URL ---
try:
    r2_cfg = Config(
        signature_version="s3v4",
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    )
except TypeError:
    r2_cfg = Config(signature_version="s3v4")

s3 = boto3.client(
    "s3",
    endpoint_url=f"https://{ACCOUNT_ID}.r2.cloudflarestorage.com",
    aws_access_key_id=ACCESS_KEY_ID,
    aws_secret_access_key=SECRET_ACCESS_KEY,
    region_name="auto",
    config=r2_cfg,
)

print(f"Uploading {OBJECT_KEY} to R2 bucket '{BUCKET_NAME}' ...")
s3.upload_file(TAR_PATH, BUCKET_NAME, OBJECT_KEY)

url = s3.generate_presigned_url(
    "get_object",
    Params={"Bucket": BUCKET_NAME, "Key": OBJECT_KEY},
    ExpiresIn=EXPIRES_IN_SECONDS,
)

print("\n=== PASTE ONLY THIS URL INTO CHAT ===\n")
print(url)