

# Standard imports
import glob
import os
import csv

# Third-party imports
import pandas as pd
import numpy as np


def get_chat_folders(base_folder="messages"):
    """
    Returns a sorted list of chat folder names (one per group chat) found
    directly under base_folder.

    Raises:
        FileNotFoundError: If the base folder doesn't exist or contains no subfolders.
    """
    if not os.path.isdir(base_folder):
        raise FileNotFoundError(f"Folder '{base_folder}' does not exist.")

    folder_names = sorted(
        name for name in os.listdir(base_folder)
        if os.path.isdir(os.path.join(base_folder, name))
    )

    if not folder_names:
        raise FileNotFoundError(f"No chat folders found in '{base_folder}'.")

    print(f"Detected {len(folder_names)} chat folder(s): {', '.join(folder_names)}")

    return folder_names


def get_json_file_paths(folder_path="messages"):
    """
    Returns a sorted list of .json file paths from the given folder.

    Raises:
        FileNotFoundError: If the folder doesn't exist or contains no .json files.
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder '{folder_path}' does not exist.")
    
    file_paths = sorted(glob.glob(os.path.join(folder_path, "*.json")))

    if not file_paths:
        raise FileNotFoundError(f"No JSON files found in folder '{folder_path}'.")

    print(f"Detected {len(file_paths)} JSON file(s):")
    for path in file_paths:
        print(path)

    return file_paths


def load_messages_csv(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(
        filepath,
        sep=";",
        decimal=".",
        quoting=csv.QUOTE_ALL
    )

    # Convert columns to proper types
    df["datetime"] = pd.to_datetime(df["datetime"])

    # Convert 'date' column to datetime.date objects
    df["date"] = pd.to_datetime(df["date"]).dt.date

    # Convert 'time' column to datetime.time objects with seconds precision
    df["time"] = pd.to_datetime(df["time"], format="%H:%M:%S").dt.time

    # Explicitly cast string columns to object/string type
    str_cols = ["sender_name", "content", "reactions", "media"]
    if "chat_name" in df.columns:
        str_cols.append("chat_name")
    for col in str_cols:
        df[col] = df[col].astype(str)

    # Cast bool column
    df["is_unsent"] = df["is_unsent"].astype(bool)

    # Cast integer columns
    int_cols = ["timestamp_ms", "content_len", 'Photos', 'Videos', 'GIFs', 'Audio', 'FB posts', 'Files', 'Stickers']
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype("int64")

    # Cast float column
    df["call_duration"] = pd.to_numeric(df["call_duration"], errors='coerce').astype("float64")

    # Convert 'nan' strings to real NaN
    df['content'] = df['content'].replace("nan", np.nan)
    df['media'] = df['media'].replace("nan", np.nan)
    df['reactions'] = df['reactions'].replace("nan", np.nan)

    df["content"] = df["content"].str.strip()

    return df