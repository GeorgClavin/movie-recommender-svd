# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

** I ended up finding that iterative SVD with k=5 performed the best of the 7 models with an RMSE of .9206, which was around 3.6% better than my User and Movie effects baseline of .9545. I also found out that SVD could identify patterns in movie preferences without knowing the actual genres of the movies. **

# The question

Could I predict what movies someone could enjoy based on how other people have rated them? For this project, I used movie ratings and linear algebra to create a recommendation system that could predict ratings for some movies someone hasn't watched

# The idea

I used the MovieLens 100k dataset which contained 100000 ratings from 943 users with 1682 movies, a lot of ratings. I organized these ratings into a matrix where each row would represent a user and each column would represent a movie. An interesting thing is that 94% of the matrix had missing values because not every user had rated every movie.

I created simple prediction models using averages and user and movie effects. I then used SVD to find patterns in people's ratings and predict the missing values for movies without a rating for each user. I separated about 10% of the original ratings for testing so we could compare how accurate the different models performed.

# Results

1. Low rank SVD performed better than simple average models when we subtracted the baseline one first. The user and movie effects baseline had an RMSE of .9545, while Model 2 with k=15 had an RMSE of .9250. Iterative SVD performed even better with an RMSE of .9206 at k=5.

![Test error against k](figures/rmse_vs_k.png)

2. SVD found patterns in the movie preferences without even knowing the genre of movie. In the Milestone 4, I found that one hidden factor seperated darker movies from action and adventure movies, while another separated sci-fi and actions movies from musicals and family movies. After adding my own ratings for 10 movies, I found that 9 out of the top 10 recommendation were from the same baseline model. However, SVD lowered the predicted rating for Return of the Jedi by .32 stars and The Empire Strikes Back by .28 stars, showing how the model adjusted predictions based on my preferences.

# Limitations

Here is a limitation, the recommendation system doesn't always know someone's preferences accurately, especially when they have only rated a few movies. After entering my 10 ratings, majority of the top recommendations were still the same as the baseline model. Also, increating the number of factors in SVD doesn't always improve predictions because the model could be overfitting the data.

# How to run it

Open any of the notebooks in the notebooks/ folder and click "Open in Colab." Then select the Run all thing.

Each notebook loads the MovieLens 100k dataset when needed. The reusable Python functions are located in src/evaluate.py and src/models.py

# Data and references

MovieLens 100K, GroupLens Research: https://grouplens.org/datasets/movielens/100k/. The dataset is not included in this repository, as required by its license.

F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets: History and Context, ACM Transactions on Interactive Intelligent Systems, 5(4).

C. Eckart and G. Young (1936), The Approximation of One Matrix by Another of Lower Rank, Psychometrika, 1, 211–218.

# Use of AI tools

I used ChatGPT to troubleshoot coding errors in Google Colab, check my code and calculations, review my written conclusions, and make sure my files were organized and submitted correctly through GitHub.

# About

Georg Clavin, MATH 344L, University of South Carolina, Fall 2026.
