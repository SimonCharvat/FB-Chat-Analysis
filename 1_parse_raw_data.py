
# TODO:
# - call duration

# Standard imports
import json
import os
import re
import csv
import datetime
from functools import partial

# Third-party imports
import pandas as pd

# Local imports
import utils



chat_names = utils.get_chat_folders()


final_column_order = [
    'chat_name',         # which group chat the message belongs to
    'sender_name',       # who sent the message
    'timestamp_ms',      # original timestamp
    'datetime',          # human-readable timestamp
    'date',              # human-readable date
    'time',              # human-readable time
    'day_of_week',       # human-readable day of week
    'is_unsent',         # flag for unsent messages
    
    'content',           # main message text
    'content_len',       # length of main message text
    'reactions',         # emoji reactions
    'reactions_len',     # number of reactions
    'media',             # summary string of media types
    
    # Media counts
    'photos',
    'videos',
    'gifs',
    'audio_files',
    'files',
    'sticker',
    'share',
    
    # Call duration
    'call_duration',
    
    # Any additional processed/derived columns could follow
]



# fix bad facebook encoding to utf-8
# https://stackoverflow.com/questions/50008296/facebook-json-badly-encoded
fix_mojibake_escapes = partial(
    re.compile(rb'\\u00([\da-f]{2})').sub,
    lambda m: bytes.fromhex(m[1].decode()),
)

def load_messages_file(file_path) -> dict:

    with open(os.path.join(file_path), 'rb') as binary_data:
        repaired = fix_mojibake_escapes(binary_data.read())

    data = json.loads(repaired)
    messages = data["messages"]

    return messages

# Define list of media columns
#media_column_list = ["photos", "videos", "gifs", "audio_files", "share", "files", "sticker"]

# Define mapping from column names to display names
media_column_mapping = {
    'photos': 'Photos',
    'videos': 'Videos',
    'gifs': 'GIFs',
    'audio_files': 'Audio',
    'share': 'FB posts',
    'files': 'Files',
    'sticker': 'Stickers'
}

def summarize_all_media(row):
    parts = []
    for col, display in media_column_mapping.items():
        items = row.get(col)
        if isinstance(items, list) and len(items) > 0:
            parts.append(f"{display} ({len(items)})")
    return ", ".join(parts)

def get_list_count(items):
    if isinstance(items, list):
        return len(items)
    return 0


def reactions_to_string(reactions):
    if isinstance(reactions, list):
        return ''.join(
            re.sub(r'\ufe0f|\u200d|\u2640|\u2642|[\U0001F3FB-\U0001F3FF]', '', r.get('reaction', '')) # Remove decorators like race and gender
            for r in reactions
        )
    return pd.NA


def process_chat_messages(file_paths: list, chat_name: str) -> pd.DataFrame:
    """
    Loads and processes all message JSON files belonging to a single group chat
    into a fully cleaned and ordered DataFrame.
    """

    # List of dataframes with the data
    file_dataframes = []

    for file_path in file_paths:
        # Load messages from file as a dictionary
        message_file = load_messages_file(file_path)

        # Convert it to a dataframe and append
        file_dataframes.append(pd.DataFrame(message_file))

    # Merge all dataframes
    messages_df = pd.concat(file_dataframes, ignore_index=True)

    # Tag every message with the group chat it belongs to
    messages_df["chat_name"] = chat_name

    # Add length of message text
    messages_df["content_len"] = messages_df.apply(lambda row: len(row["content"]) if isinstance(row["content"], str) else pd.NA, axis=1)

    # Create summarization column for media
    messages_df["media"] = messages_df.apply(summarize_all_media, axis=1)

    # Convert is_unsent to boolean
    messages_df['is_unsent'] = messages_df['is_unsent'].astype('boolean').fillna(False)

    # Parse timestamp
    messages_df["datetime"] = pd.to_datetime(messages_df["timestamp_ms"], unit='ms')
    messages_df["date"] = messages_df["datetime"].dt.date
    messages_df["time"] = messages_df["datetime"].dt.round('1s').dt.time
    messages_df["day_of_week"] = messages_df["datetime"].dt.day_name()

    # Convert reactions dictionary to a simple string
    messages_df['reactions_len'] = messages_df['reactions'].apply(get_list_count)
    messages_df['reactions'] = messages_df['reactions'].apply(reactions_to_string)

    # Convert the media columns to pure count
    for col_name in media_column_mapping.keys():
        messages_df[col_name] = messages_df[col_name].apply(get_list_count)

    # Drop unused columns
    messages_df = messages_df.drop(columns=["is_geoblocked_for_viewer", "is_unsent_image_by_messenger_kid_parent"])

    # Add any expected columns missing from the source data (e.g. call_duration)
    for col_name in final_column_order:
        if col_name not in messages_df.columns:
            messages_df[col_name] = pd.NA

    # Reorder columns
    messages_df = messages_df[final_column_order]

    # Rename columns
    messages_df = messages_df.rename(columns=media_column_mapping)

    # Sort by timestamp chronologically
    messages_df = messages_df.sort_values(by='timestamp_ms', ascending=True).reset_index(drop=True)

    return messages_df


# Process each group chat folder independently and save its own CSV
chat_dataframes = []

for chat_name in chat_names:
    chat_folder = os.path.join("messages", chat_name)
    file_paths = utils.get_json_file_paths(chat_folder)

    chat_df = process_chat_messages(file_paths, chat_name)
    chat_dataframes.append(chat_df)

    chat_csv_path = os.path.join(chat_folder, "messages.csv")
    chat_df.to_csv(chat_csv_path, index=False, sep=";", decimal=".", quoting=csv.QUOTE_ALL)

    print(f"[{chat_name}] Saved {len(chat_df)} messages to {chat_csv_path}")

# Also save a combined CSV with all chats (used e.g. by the flaskr viewer)
messages_df = pd.concat(chat_dataframes, ignore_index=True)
messages_df = messages_df.sort_values(by='timestamp_ms', ascending=True).reset_index(drop=True)
messages_df.to_csv("messages.csv", index=False, sep=";", decimal=".", quoting=csv.QUOTE_ALL)

print(messages_df)
