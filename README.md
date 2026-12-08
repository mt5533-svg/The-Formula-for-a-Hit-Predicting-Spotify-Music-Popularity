# The Formula for a Hit: Predicting Spotify Music Popularity

**Authors:** Max Tian and Jessica Yuan
**Institution:** New York University  
**Course:** Programming Tools for the Data Scientist
**Semester:** Fall 2026

## 1. Project Overview

We often find ourselves putting in our AirPods or putting on our headphones the second we get out of our seat. Our interest in all genres of music drew us to investigate what actually makes a song popular. With the rise of music streaming platforms such as Spotify, millions of songs are readily accessible to listeners worldwide. However, while some songs achieve widespread popularity, others receive relatively little attention. This project investigates the relationship between musical characteristics and Spotify popularity through exploratory data analysis, machine learning, grouped cross-validation, and statistical uncertainty estimation. Rather than focusing exclusively on maximizing predictive accuracy, our project investigates how much predictive information audio characteristics provide beyond music genre alone.

## 2. Research Question

**To what extent do audio characteristics improve the prediction of Spotify song popularity beyond music genre alone, and how do these relationships vary across genres?**

Our initial expectations were that:

- Combining audio characteristics with genre information would improve predictive performance relative to using genre alone.
- The relationships between individual audio characteristics and popularity would differ across musical genres.
- A more flexible machine learning algorithm might capture nonlinear relationships that traditional linear regression could not.

## 3. Dataset

Our project uses the Spotify Tracks Dataset, available on Kaggle.

**Dataset source:**  
https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

### Dataset Overview

| Characteristic | Description |
|---|---|
| Original observations | 114,000 |
| Original columns | 21 |
| Music genres | 114 |
| Unique tracks after preprocessing | 89,740 |
| Machine learning sample | 20,000 |
| Target variable | Spotify popularity |
| Popularity scale | 0–100 |
| Random seed | 42 |

### Audio Features

The following ten audio characteristics were used in our predictive models:

| Feature | Description |
|---|---|
| Duration | Length of the track in minutes |
| Danceability | How suitable a track is for dancing |
| Energy | Perceived intensity and activity |
| Loudness | Overall loudness measured in decibels |
| Speechiness | Presence of spoken words |
| Acousticness | Degree to which a track is acoustic |
| Instrumentalness | Likelihood that a track contains no vocals |
| Liveness | Likelihood that a track was performed live |
| Valence | Musical positivity conveyed by a track |
| Tempo | Estimated beats per minute |

Music genre was also included as a separate predictive feature.

## 4. Data Cleaning and Preprocessing

Before conducting our analysis, we performed several preprocessing procedures to improve data quality and prevent misleading results.

### 4.1 Initial Data Cleaning

- Removed an unnecessary index column.
- Examined missing values and removed one observation with missing essential identifying information.
- Investigated unusual values and potential outliers.
- Converted track duration from milliseconds to minutes.
- Retained zero-popularity tracks because zero is a valid value of the target variable.

### 4.2 Consolidation of Repeated Tracks

The original dataset contained repeated track IDs because individual songs could belong to multiple genres.

Treating these entries as independent observations could distort our exploratory analysis and introduce data leakage during model evaluation.

We therefore consolidated observations sharing the same track ID by:

- Averaging their recorded popularity scores.
- Preserving their associated genres.
- Retaining their audio characteristics and artist information.

This reduced the dataset from 113,999 cleaned observations to 89,740 unique tracks.

### 4.3 Artist Collaboration Grouping

Another important methodological challenge was preventing artist overlap between training and testing datasets.

Songs from the same artist may share similar musical characteristics, production styles, audiences, and popularity patterns. Randomly splitting individual tracks could therefore produce overly optimistic estimates of predictive performance on unfamiliar artists.

However, grouping songs by individual artist names was insufficient because many songs involved collaborations between multiple artists.

We addressed this problem using NetworkX.

Our approach involved:

1. Separating collaborating artists into individual names.
2. Representing each artist as a node in a network.
3. Connecting artists who collaborated on tracks.
4. Identifying connected components within the network.
5. Assigning each track to its corresponding connected artist group.

This procedure identified 12,525 connected artist groups.

The largest connected artist group contained 38,236 tracks, representing approximately 42.61% of the full consolidated dataset.

These groups were subsequently used during cross-validation to prevent recorded artist overlap between training and testing sets.

## 5. Exploratory Data Analysis

We conducted exploratory data analysis using all 89,740 consolidated tracks.

Our exploratory analysis investigated:

- The distribution of Spotify popularity.
- Differences in popularity across genres.
- Distributions of individual audio characteristics.
- Overall correlations between audio characteristics and popularity.
- Genre-specific correlations.
- Potential nonlinear relationships between audio characteristics and popularity.

### 5.1 Popularity Distribution

The popularity distribution was non-normal and contained a considerable concentration of tracks with popularity scores of exactly zero.

Extremely popular tracks were relatively uncommon.

Within our 20,000-track modeling sample:

- 2,071 tracks had popularity scores of exactly zero.
- Only 103 tracks had popularity scores above 80.

This uneven distribution is particularly important when evaluating the ability of our models to predict highly popular songs.

### 5.2 Popularity Across Genres

We observed substantial differences in average popularity and popularity distributions across musical genres.

However, considerable variation also existed within individual genres.

These findings suggested that genre contains meaningful predictive information but cannot fully explain differences in popularity between individual tracks.

### 5.3 Overall Audio Feature Correlations

Individual audio characteristics generally exhibited weak linear correlations with popularity.

Instrumentalness had the strongest absolute overall correlation with popularity, at approximately -0.128.

Other characteristics, including energy, tempo, and valence, exhibited correlations close to zero.

These findings suggested that individual audio characteristics have limited explanatory power when examined across all genres collectively.

### 5.4 Genre-Specific Relationships

Although overall correlations were generally weak, more distinctive relationships appeared when examining individual genres.

Selected examples include:

| Audio Feature | Genre | Correlation with Popularity |
|---|---|---:|
| Acousticness | Hip-hop | +0.277 |
| Acousticness | Classical | -0.326 |
| Energy | Classical | +0.410 |
| Energy | Metal | -0.094 |
| Danceability | Classical | +0.212 |
| Danceability | Hip-hop | -0.276 |
| Duration | Jazz | +0.303 |

These contrasting relationships suggest that the associations between audio characteristics and popularity are genre-dependent.

Examining the dataset collectively may therefore obscure relationships that exist within individual genres.

All exploratory visualizations and additional analyses are available in the project notebook.
