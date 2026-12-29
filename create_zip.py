import os
import zipfile

# Project folder
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ZIP file will be created outside project folder
ZIP_PATH = os.path.join(
    os.path.dirname(PROJECT_DIR),
    "Plant_Disease_Detection.zip"
)

# Folders to exclude
EXCLUDED_DIRS = {
    "venv",
    ".venv",
    "__pycache__",
    ".git"
}

with zipfile.ZipFile(
    ZIP_PATH, "w", zipfile.ZIP_DEFLATED
) as zipf:

    for root, dirs, files in os.walk(PROJECT_DIR):

        # Automatically skip excluded folders
        dirs[:] = [
            folder for folder in dirs
            if folder not in EXCLUDED_DIRS
        ]

        for file in files:
            file_path = os.path.join(root, file)

            arcname = os.path.relpath(
                file_path, PROJECT_DIR
            )

            zipf.write(file_path, arcname)

print("\nZIP CREATED SUCCESSFULLY!")
print("ZIP Location:", ZIP_PATH)
print("venv folder excluded.")