# 📊 FB Chat Analysis

A Python project that analyzes Facebook chat data to generate insightful statistics and visualizations. Supports analyzing multiple group chats at once, with per-chat outputs plus cross-chat comparison charts. Includes a simple Flask web app for browsing and searching chat messages, with a dropdown to switch between group chats.

---

## 🚀 Features

- Parses Facebook chat data downloaded in JSON format
- Supports multiple group chats, each in its own subfolder under `messages/`
- Merges each chat's JSON message files into its own CSV, plus a combined CSV of all chats
- Generates static plots with chat statistics, saved per chat under `outputs/<chat_name>/`
- Generates cross-chat comparison charts under `outputs/comparison/`
- Interactive Flask app to browse and search messages, with a dropdown to switch between group chats

---

## 📁 Project Structure

```
FB-Chat-Analysis/
├── 1_parse_raw_data.py       # Loads and processes raw JSON chat data per group chat
├── 2_static_analysis.py      # Generates per-chat plots/statistics and cross-chat comparisons
├── messages.csv              # Combined preprocessed chat data for all chats (generated)
├── requirements.txt          # Required libraries
├── utils.py                  # Utility functions
├── visualize.py              # Plotting helpers
├── flaskr/                   # Flask web app
│   ├── __init__.py           # Starts the Flask app
│   └── templates/
│       └── index.html        # Web UI (includes group chat dropdown)
├── messages/                 # Folder for downloaded JSON files, one subfolder per group chat
│   ├── group-chat-one/
│   │   ├── message_1.json
│   │   ├── ...
│   │   └── messages.csv      # Preprocessed data for this chat (generated)
│   └── group-chat-two/
│       ├── message_1.json
│       ├── ...
│       └── messages.csv      # Preprocessed data for this chat (generated)
├── outputs/                  # Generated plots (gitignored)
│   ├── group-chat-one/       # Plots for this chat
│   ├── group-chat-two/       # Plots for this chat
│   └── comparison/           # Cross-chat comparison plots
└── .gitignore
```

---

## 📥 Getting the Data

1. Go to [Facebook Download Your Information](https://accountscenter.facebook.com/info_and_permissions/dyi)
2. Choose **Messages** as the data type
3. Select **JSON** format
4. Download and extract all the archive files
5. Look through the extracted folders to find the chat(s) you want to analyze:
    - _facebook-your_name-aaaa.zip/your_facebook_activity/messages/inbox/your_chat_name_
6. One (or more) of the archives will contain files like `message_1.json`, `message_2.json`, etc.
7. For each group chat you want to analyze, create a subfolder under `/messages/` (the folder name becomes the chat's display name) and copy **all** of that chat's JSON files into it, e.g.:
    - `messages/group-chat-one/message_1.json`
    - `messages/group-chat-two/message_1.json`

---

## ⚙️ How to Run

### 1. Preprocess the Chat Data

Run the script to combine and clean the message files for every chat found under `messages/`:

```bash
python 1_parse_raw_data.py
```

This saves a `messages.csv` inside each chat's own folder (e.g. `messages/group-chat-one/messages.csv`), as well as a combined `messages.csv` at the project root (used by the Flask app).

---

### 2. Generate Static Plots

```bash
python 2_static_analysis.py
```

This script analyzes each group chat independently, saving its plots to `outputs/<chat_name>/` (e.g. message frequency per sender, chat activity over time, etc.). It then generates cross-chat comparison plots in `outputs/comparison/`:

- `messages_per_month_comparison.png` — total messages per month, one line per group chat
- `user_chat_ratio_over_time.png` — when there are exactly 2 group chats, one line per user showing the share (%) of their messages sent to the first chat vs. the second, over time
- `user_chat_ratio_over_time/<user>.png` — when there are 3+ group chats, one chart per user with one line per chat, showing the share (%) of that user's messages sent to each chat over time

---

### 3. Run the Flask App

To browse and search messages via a local web interface:

```bash
cd flaskr
python -m flask run
```

Then visit `http://127.0.0.1:5000/` in your browser. Use the dropdown at the top of the page to switch between group chats — selecting a different chat loads that chat's data independently (search, pagination, and jump-to-date reset for the newly selected chat).

---

## 🧩 Requirements

- Python 3.10+
- Flask
- Pandas
- Numpy
- Matplotlib
- Seaborn

Install requirements via:

```bash
pip install -r requirements.txt
```

---

## 📌 Notes

- Only private messages (not comments or posts) are supported.
- Each group chat must have its own subfolder under `messages/` containing all of that chat's JSON files before running the scripts.

