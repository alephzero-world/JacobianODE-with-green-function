import numpy as np
from scipy.linalg import expm

from experiments.exp_ecog_green.analysis import integrate_transition,response_metrics,select_start_indices


def test_constant_jacobian_matches_matrix_exponential():
    jacobian=np.repeat(np.diag([0.2,-0.1])[None,:,:],101,axis=0)
    phi=integrate_transition(jacobian,0.01,0,100,"expm_midpoint")
    np.testing.assert_allclose(phi[-1],expm(jacobian[0]),rtol=1e-12,atol=1e-12)


def test_response_metrics_follow_receiver_seed_convention():
    phi=np.repeat(np.eye(2)[None,:,:],3,axis=0); phi[:,1,0]=2.0
    metric=response_metrics(phi,0.5)
    assert metric["energy"][1,0]==4.0
    assert metric["spread"][0]==4.0 and metric["spread"][1]==0.0
    assert metric["ratio"][1,0]==1.0 and metric["n_eff"][0]==1.0
    assert np.isnan(metric["n_eff"][1])


def test_start_selection_respects_horizon_and_margins():
    starts,steps=select_start_indices(1000,0.004,0.2,0.1,0.05,125,0.0)
    assert steps==50 and starts[0]==12
    assert np.all(starts+steps<1000-12)
