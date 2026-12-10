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

## 6. Machine Learning Methodology

### 6.1 Modeling Sample

Due to computational resource limitations on JupyterHub, we used a reproducible random sample of 20,000 unique tracks for predictive modeling.

The full consolidated dataset was retained for exploratory data analysis.

A fixed random seed of 42 was used to ensure reproducibility.

### 6.2 Cross-Validation Strategy

Rather than relying on a single train-test split, we implemented two-fold grouped cross-validation using GroupKFold.

Cross-validation allowed every track in our modeling sample to receive an out-of-fold prediction.

Traditional K-fold cross-validation could introduce artist overlap because tracks belonging to the same artist or connected artists might appear in both training and testing datasets.

GroupKFold addressed this problem by keeping entire connected artist groups together.

We verified that:

- No track IDs overlapped between training and testing sets within each fold.
- No recorded artist names overlapped between training and testing sets within each fold.
- All model configurations were evaluated using identical validation folds.

Two folds were selected due to computational limitations and the uneven sizes of the connected artist groups.

Although this approach limits our ability to evaluate performance across a larger number of validation partitions, it preserves the integrity of our artist groups and allows every sampled track to receive an out-of-fold prediction.
### 6.3 Genre-Average Baseline

Before implementing machine learning models, we established a simple genre-average baseline.

The baseline predicts a track's popularity using the average popularity of tracks belonging to its genre in the training dataset.

For tracks belonging to multiple genres, predictions were calculated by averaging their corresponding genre-level predictions.

For genres unavailable in the training data, the overall training-set popularity mean was used as a fallback.

All averages were calculated exclusively from training data to avoid target leakage.

This baseline provides a benchmark for determining whether more complex machine learning models offer meaningful predictive improvements.

### 6.4 Machine Learning Algorithms

We implemented two regression algorithms.

#### Linear Regression

Linear regression provides a relatively simple and interpretable approach to modeling additive relationships between predictive features and popularity.

#### Random Forest Regression

Random forest is an ensemble learning algorithm that constructs multiple decision trees and averages their predictions.

We selected random forest because it can capture nonlinear relationships and interactions between variables.

Our random forest configuration was:

- Number of decision trees: 50
- Maximum tree depth: 10
- Minimum samples per leaf: 10
- Random seed: 42
- Processing jobs: 1

These parameters were selected to balance model complexity and computational feasibility.

### 6.5 Feature Sets

For each machine learning algorithm, we evaluated three separate feature sets:

| Feature Set | Description |
|---|---|
| Genre Only | Music genre indicators |
| Audio Only | Ten audio characteristics |
| Genre + Audio | Combined genre and audio characteristics |

Genre information was represented using multi-hot encoding to accommodate tracks associated with multiple genres.

This produced six machine learning configurations, in addition to the genre-average baseline.

Comparing genre-only models against combined-feature models allowed us to investigate the additional predictive value of audio characteristics.

### 6.6 Evaluation Metrics

We evaluated predictive performance using three metrics:

**Mean Absolute Error (MAE)**

Measures the average absolute difference between predicted and actual popularity scores. Lower values indicate better performance.

**Root Mean Squared Error (RMSE)**

Measures prediction error while placing greater weight on larger errors.

**R-squared (R²)**

Measures predictive performance relative to predicting the overall observed mean.

MAE was selected as our primary evaluation metric because it provides an interpretable measure of prediction error in popularity points.

## 7. Model Performance and Results

### 7.1 Overall Predictive Performance

| Model | MAE |
|---|---:|
| Genre-Average Baseline | 13.040 |
| Linear Regression - Genre + Audio | 13.073 |
| Linear Regression - Genre Only | 13.103 |
| Random Forest - Audio Only | 16.392 |
| Random Forest - Genre + Audio | 16.533 |
| Random Forest - Genre Only | 16.711 |
| Linear Regression - Audio Only | 16.928 |

Contrary to our initial expectations, the genre-average baseline achieved the lowest overall MAE.

The baseline achieved:

- MAE: 13.040
- RMSE: 18.474
- R²: 0.193

The best-performing machine learning configuration was linear regression incorporating both genre and audio characteristics.

However, it did not outperform the genre-average baseline.

These results demonstrate that greater model complexity does not necessarily translate into greater predictive accuracy.

### 7.2 Additional Predictive Value of Audio Characteristics

| Algorithm | Genre Only MAE | Genre + Audio MAE | MAE Reduction | Percentage Improvement |
|---|---:|---:|---:|---:|
| Linear Regression | 13.103 | 13.073 | 0.030 | 0.232% |
| Random Forest | 16.711 | 16.533 | 0.178 | 1.065% |

Both algorithms experienced marginal improvements when audio characteristics were introduced.

However, the magnitude of these improvements was relatively small, and neither combined-feature model outperformed the genre-average baseline.

These findings suggest that audio characteristics provide limited additional predictive value beyond music genre under our chosen modeling framework.

## 8. Statistical Uncertainty and Bootstrap Analysis

To investigate the uncertainty surrounding differences in predictive performance, we implemented paired group-level bootstrap resampling.

### 8.1 Bootstrap Methodology

Our procedure involved:

1. Generating out-of-fold predictions for each model.
2. Calculating absolute prediction errors for every track.
3. Resampling connected artist groups with replacement.
4. Comparing the prediction errors of both models on identical resampled tracks.
5. Calculating the difference in MAE.
6. Repeating the procedure 1,000 times.
7. Constructing percentile-based 95% confidence intervals.

The procedure was paired because both models were evaluated on the same resampled observations.

Resampling occurred at the artist-group level rather than the individual-track level to account for dependencies between connected artists.

A positive MAE reduction indicates that the second model performs better than the first.

### 8.2 Bootstrap Results

| Comparison | MAE Reduction | Lower 95% CI | Upper 95% CI |
|---|---:|---:|---:|
| Linear Regression: Adding Audio | 0.030 | -0.000* | 0.097 |
| Random Forest: Adding Audio | 0.178 | 0.082 | 0.372 |
| Linear Regression Combined vs. Baseline | -0.033 | -0.145 | 0.201 |
| Random Forest Combined vs. Baseline | -3.494 | -3.824 | -3.191 |

*Lower confidence bound displayed to three decimal places.

The confidence interval for linear regression's additional audio value reached approximately zero, suggesting uncertainty surrounding its improvement.

Random forest's confidence interval was entirely positive when comparing genre-only and combined-feature models. However, its observed improvement of 0.178 popularity points was small in practical terms.

Neither combined-feature model demonstrated a clear improvement over the genre-average baseline.

These results highlight the importance of distinguishing statistical evidence from practical significance.

## 9. Sensitivity Analysis

Because the largest connected artist group represented approximately 42.61% of the consolidated dataset, we investigated whether our findings were sensitive to its presence.

We compared prediction performance across:

- All modeling tracks.
- Tracks belonging exclusively to the largest connected artist group.
- Tracks excluding the largest connected artist group.

When evaluating only the largest group, adding audio characteristics slightly increased prediction errors for both algorithms.

When excluding this group, the MAE reductions associated with adding audio characteristics increased to:

- Linear regression: 0.070
- Random forest: 0.315

These findings demonstrate that the additional predictive value of audio characteristics depends partly on artist-group composition.

This analysis used existing out-of-fold predictions rather than retraining the models after excluding the largest group.

## 10. Prediction Errors Across Popularity Ranges

We also investigated whether our models performed consistently across different levels of popularity.

| Actual Popularity Range | Genre Baseline MAE | Linear Regression Combined MAE | Random Forest Combined MAE |
|---|---:|---:|---:|
| Exactly 0 | 30.423 | 30.043 | 32.365 |
| Above 0–20 | 10.707 | 10.835 | 19.448 |
| Above 20–40 | 6.827 | 7.170 | 7.211 |
| Above 40–60 | 11.355 | 11.224 | 14.373 |
| Above 60–80 | 24.086 | 23.803 | 31.645 |
| Above 80–100 | 36.477 | 36.284 | 49.654 |

Our models were generally more accurate when predicting moderately popular tracks and struggled when predicting songs at either extreme of the popularity distribution.

For example, the genre-average baseline achieved an MAE of 6.827 for tracks scoring above 20 and up to 40, compared with 36.477 for tracks scoring above 80.

One possible explanation is the limited representation of extremely popular songs within the modeling sample.

These findings demonstrate that overall evaluation metrics can conceal substantial differences in predictive accuracy across popularity ranges.

## 11. Limitations

Several limitations should be considered when interpreting our findings.

### Dataset Representativeness

The dataset was sampled across 114 musical genres and may not represent Spotify's entire music library.

Tracks belonging to multiple genres also contribute to multiple genre-level exploratory summaries.

### Missing Explanatory Variables

Our models do not incorporate several potentially important factors influencing music popularity, including:

- Artist reputation
- Marketing expenditure
- Playlist placement
- Social media exposure
- Release timing
- Existing fan communities

### Artist-Group Imbalance

The largest connected artist group accounts for approximately 42.61% of the consolidated dataset.

Although connected-component grouping prevents artist overlap, the uneven sizes of these groups may introduce substantial differences between training and testing distributions.

### Computational Constraints

Computational limitations required us to use a 20,000-track modeling sample and two-fold grouped cross-validation.

Random forest parameters were fixed rather than extensively optimized through hyperparameter tuning.

Consequently, our results should not be interpreted as evidence that more sophisticated models could never outperform the baseline.

### Statistical Uncertainty

Our bootstrap confidence intervals were calculated using fixed out-of-fold predictions rather than repeatedly retraining models.

The intervals therefore do not capture all uncertainty associated with model training or alternative validation partitions.

The disproportionately large artist group also limits the reliability of group-level bootstrap uncertainty estimates.

### Association Rather Than Causation

Our analysis uses observational data.

Therefore, the relationships identified represent statistical associations rather than causal effects.

We cannot conclude that changing a particular musical characteristic will cause a track to become more popular.

## 12. Conclusion

This project investigated whether audio characteristics improve Spotify popularity predictions beyond music genre alone and whether these relationships differ across musical genres.

Our principal findings were:

- Music genre provided substantial predictive information.
- The genre-average baseline achieved better overall predictive performance than all six machine learning configurations.
- Audio characteristics provided only marginal additional predictive improvements.
- Relationships between audio characteristics and popularity varied considerably across genres.
- Predicting exceptionally popular or unpopular tracks remained particularly challenging.
- Model performance differences were sensitive to artist-group composition.

Ultimately, our results suggest that there is no universal formula for predicting a hit song based on musical characteristics alone.

Although genre and audio features provide useful information, broader contextual factors may be necessary to improve the prediction of music popularity.

Future research could incorporate additional variables, larger modeling samples, more extensive validation procedures, and optimized machine learning models.

## 13. Repository Structure

The repository contains the following project files:

- `spotify_analysis.ipynb` — Complete project notebook containing code, exploratory visualizations, machine learning models, statistical analysis, and conclusions.
- `requirements.txt` — Python libraries and package versions required to reproduce the analysis.
- `README.md` — Project documentation, methodology, findings, and execution instructions.
- `.gitignore` — Excludes temporary and automatically generated files.

The original dataset is named `dataset.csv`.

Model-training checkpoints are automatically generated during notebook execution and are not required in the submitted repository.

## 14. How to Reproduce the Analysis

### Step 1: Download the Repository

Clone the repository or download its contents using GitHub's Download ZIP option.

### Step 2: Obtain the Dataset

Download the Spotify Tracks Dataset from:

https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

Extract the dataset and place `dataset.csv` in the same directory as `spotify_analysis.ipynb`.

### Step 3: Install Dependencies

Install the required Python libraries using:

```bash
pip install -r requirements.txt
```

The project uses the following principal libraries:

- pandas
- NumPy
- Matplotlib
- Seaborn
- NetworkX
- scikit-learn
- threadpoolctl
- SciPy

### Step 4: Run the Notebook

Open `spotify_analysis.ipynb` using Jupyter Notebook or JupyterLab.

Run all notebook cells sequentially from top to bottom.

The notebook uses a fixed random seed of 42 to support reproducibility.

Model training may take varying amounts of time depending on available computational resources.

## 15. Individual Team Member Contributions

### Max Tian
I mainly worked on the machine learning and statistical analysis parts of the project. After the data was cleaned and prepared, I created three different feature sets: genre only, audio characteristics only, and a combination of both. I used two-fold grouped cross-validation to make sure that artists did not overlap between the training and testing sets. I also created a genre-average baseline so that we had something to compare our machine learning models against. I trained both linear regression and random forest models and compared their performance using MAE, RMSE, and R-squared. To better understand how reliable our results were, I used bootstrap resampling to calculate confidence intervals and conducted a sensitivity analysis to see how much the largest artist group affected our results. I also looked at how well our models performed across different popularity ranges.

### Jessica Yuan
I completed the project setup and data loading, initial data exploration, data cleaning and preprocessing, and exploratory data analysis. After loading the dataset, I examined the data to look for data quality issues. Missing values were handled by removing the tracks that had missing identifiers needed for further analysis. I consolidated repeated tracks, which had consistent information apart from genre and popularity score, so I averaged the popularity score and kept all genres associated with the track as a tuple. I created a network to identify artist collaborations and group them in order to eliminate overlap between training and testing sets during cross-validation. I also explored various relationships of Spotify popularity score, genre, and audio characteristics through bar charts, correlation matrix, and other forms of visualization.

### Collaborative Contributions
We worked together throughout the project, starting with choosing our topic, finding a suitable dataset, and developing our research question. We regularly discussed our findings and made adjustments to our approach based on the results we were getting. We also worked together to interpret the results, discuss why some of our findings were different from what we initially expected, and identify the limitations of our project. Finally, we collaborated on putting together our presentation, organizing the GitHub repository, writing the README, and reviewing the notebook before submission.

## 16. Acknowledgments and References

Maharshi Pandya. Spotify Tracks Dataset. Kaggle.

https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

