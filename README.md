```markdown
# GenreLens: Audio Feature Fingerprinting for Music Genre Prediction

## Overview

GenreLens is a machine learning project focused on music genre classification.  The goal is to accurately predict the genre of a musical track by analyzing its audio features, such as tempo, rhythm, and harmonic content.  This project utilizes these extracted audio features to train a model capable of classifying songs into various genres.

## How to Run

To run this project, follow these steps:

1.  **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd GenreLens
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**

    ```bash
    python main.py
    ```

## Example Output

The `main.py` script will process audio files and output the predicted genre for each track.  The output will typically be in the form of a list or table, displaying the filename and the corresponding predicted genre.  For example:

```
Filename: song1.mp3, Predicted Genre: Pop
Filename: song2.wav, Predicted Genre: Rock
Filename: song3.ogg, Predicted Genre: Electronic
```

**Note:** The specific format and content of the output may vary depending on the configuration and the input audio files.
```