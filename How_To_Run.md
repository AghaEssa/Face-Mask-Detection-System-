# How to Run the Project (Simple Guide)

Follow these steps to run your **Face Mask Detection** project from scratch.

### Step 0: Install Requirements
Open your terminal (Command Prompt) in this folder and run:
```bash
pip install -r requirements.txt
```

---

### Step 1: Collect Data (Images) 📸
Run the first script to take pictures of yourself.
```bash
python 1_data_collector.py
```
1.  The camera will open.
2.  **Wear a Mask** and press the **`1`** key multiple times (aim for 50-100 photos). Move your head slightly for better variety.
3.  **Remove the Mask** and press the **`2`** key multiple times (aim for 50-100 photos).
4.  Press **`q`** to close the window when done.

---

### Step 2: Train the Brain (Model) 🧠
Run the training script to teach the AI.
```bash
python 2_train_model.py
```
-   Wait for the process to finish (it might take a minute).
-   It will save a file named `mask_detector.model.keras`.

---

### Step 3: Start Detection 🕵️‍♂️
Run the final script to see it in action!
```bash
python 3_detect_mask.py
```
-   The camera will open.
-   It will show a **Green Box** if you are wearing a mask.
-   It will show a **Red Box** if you are NOT wearing a mask.
-   Press **`q`** to exit.
