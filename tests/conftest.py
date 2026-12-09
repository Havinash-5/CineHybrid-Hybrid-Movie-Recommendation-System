import numpy as np
import pandas as pd
import pytest

from cinehybrid.data import Dataset
from cinehybrid.models import Context, Popularity, Content


@pytest.fixture
def tiny():
    movies = pd.DataFrame({"movieId": [10, 20, 30, 40, 50], "title": ["A", "B", "C", "D", "E"],
                           "genres": ["Action", "Drama", "Action|Comedy", "Drama", "(no genres listed)"]})
    ratings = pd.DataFrame({"userId": [1, 1, 2, 2, 3], "movieId": [10, 20, 10, 30, 40],
                            "rating": [5., 2., 4., 5., 3.], "timestamp": [1, 2, 3, 4, 5],
                            "u": [0, 0, 1, 1, 2], "i": [0, 1, 0, 2, 3]})
    data = Dataset(movies, ratings, pd.DataFrame({"movieId": [], "tag": []}), np.array([1, 2, 3]), np.array([10, 20, 30, 40, 50]))
    context = Context(data, ratings.iloc[:4].copy())
    popularity = Popularity(context)
    content = Content(context, popularity)
    return data, context, popularity, content
