import numpy as np
import pandas as pd
import pytest
import sys
import os

# Ensure the src folder is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from features import (
    parse_value_column,
    assign_treatment_control,
    build_customer_offer_matrix
)
from evaluation import compute_qini_curve, compute_auuc
from models import SLearner, TLearner

def test_parse_value_column():
    # Test dictionary value column parsing
    data = {
        'value': [
            {'offer_id': 'offer1'},
            {'amount': 10},
            {'offer id': 'offer2'},
            {'reward': 5}
        ]
    }
    df = pd.DataFrame(data)
    parsed = parse_value_column(df)
    
    assert list(parsed['offer_id']) == ['offer1', None, 'offer2', None]
    assert list(parsed['amount']) == [0, 10, 0, 0]
    assert list(parsed['reward']) == [0, 0, 0, 5]

def test_build_customer_offer_matrix():
    data = {
        'person': ['p1', 'p1', 'p1', 'p2'],
        'offer_id': ['o1', 'o1', 'o1', 'o2'],
        'event': ['offer received', 'offer viewed', 'offer completed', 'offer received'],
        'time': [0, 1, 2, 0]
    }
    df = pd.DataFrame(data)
    matrix = build_customer_offer_matrix(df)
    
    assert 'received' in matrix.columns
    assert 'viewed' in matrix.columns
    assert 'completed' in matrix.columns
    
    assert matrix.loc[matrix['person'] == 'p1', 'received'].values[0] == 1
    assert matrix.loc[matrix['person'] == 'p1', 'viewed'].values[0] == 1
    assert matrix.loc[matrix['person'] == 'p1', 'completed'].values[0] == 1
    assert matrix.loc[matrix['person'] == 'p2', 'viewed'].values[0] == 0

def test_assign_treatment_control():
    data = {
        'person': ['p1', 'p2', 'p3'],
        'offer_id': ['o1', 'o1', 'o1'],
        'received': [1, 1, 0],
        'viewed': [1, 0, 0],
        'completed': [1, 0, 1]
    }
    df = pd.DataFrame(data)
    uplift = assign_treatment_control(df)
    
    # Only received == 1 are included
    assert len(uplift) == 2
    assert list(uplift['T']) == [1, 0] # viewed maps to T
    assert list(uplift['Y']) == [1, 0] # completed maps to Y

def test_qini_curve_and_auuc():
    # Simple manual qini curve calculation check
    y_true = np.array([1, 0, 1, 0])
    treatment = np.array([1, 1, 0, 0])
    uplift_scores = np.array([0.9, 0.8, 0.1, 0.2])
    
    fraction_targeted, qini_values, baseline = compute_qini_curve(y_true, treatment, uplift_scores, n_buckets=3)
    
    assert len(fraction_targeted) == 4 # including 0
    assert fraction_targeted[0] == 0.0
    assert qini_values[0] == 0.0
    
    auuc = compute_auuc(fraction_targeted, qini_values)
    assert isinstance(auuc, float)

def test_meta_learners():
    # Verify fit and predict API of learners
    np.random.seed(42)
    X = pd.DataFrame(np.random.rand(20, 3), columns=['f1', 'f2', 'f3'])
    T = pd.Series(np.random.randint(0, 2, 20))
    Y = pd.Series(np.random.randint(0, 2, 20))
    
    s_learner = SLearner()
    s_learner.fit(X, T, Y)
    cate_s = s_learner.predict_cate(X)
    assert len(cate_s) == 20
    
    t_learner = TLearner()
    t_learner.fit(X, T, Y)
    cate_t = t_learner.predict_cate(X)
    assert len(cate_t) == 20
