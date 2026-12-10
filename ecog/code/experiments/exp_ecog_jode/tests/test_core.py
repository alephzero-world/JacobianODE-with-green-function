import numpy as np

from experiments.exp_ecog_jode.core import ARMS,GREEN_ARMS,green_predictor,initialize,matrix
from experiments.exp_ecog_jode.run import jacobian_to_physical


def test_jacobian_head_starts_at_zero_for_stable_physical_rollout():
    params=initialize(42,16,(32,32),np)
    assert np.count_nonzero(params[-1]["w"])==0
    assert np.count_nonzero(params[-1]["b"])==0
    assert np.count_nonzero(params[0]["w"])>0

def test_normalized_sode_preserves_physical_output_only_definition():
    raw=np.array([[1.0,2.0],[3.0,4.0]]); scale=np.array([10.0,2.0])
    params=({"w":np.zeros((2,4)),"b":raw.ravel()},)
    jz=matrix(params,np.zeros(2),scale,"output_only",None,np,normalized=True)
    np.testing.assert_allclose(jz,raw@np.diag(scale))
    np.testing.assert_allclose(jacobian_to_physical(jz,scale),np.diag(scale)@raw)

class _NumpyLax:
    @staticmethod
    def fori_loop(start,stop,body,value):
        for index in range(start,stop): value=body(index,value)
        return value
    @staticmethod
    def scan(body,carry,values):
        outputs=[]
        for value in values:
            carry,output=body(carry,value); outputs.append(output)
        return carry,np.stack(outputs)

class _NumpyJax:
    lax=_NumpyLax()

def test_green_rollout_scaling_modes_are_explicit():
    assert ARMS["green_rollout"]=="output_only"
    assert ARMS["gjode"]=="none"
    assert GREEN_ARMS=={"green_rollout","gjode"}

def test_green_rollout_zero_j_is_constant_velocity():
    jacobian=lambda params,state:np.zeros((*state.shape[:-1],1,1))
    predict,_,_,velocities=green_predictor(jacobian,1.0,3,2,2,_NumpyJax(),np)
    batch=np.arange(5,dtype=float).reshape(1,5,1)
    prepared=(batch,np.zeros((1,4,1)),np.zeros((1,4,1)))
    np.testing.assert_allclose(predict(None,prepared,0.0),batch,rtol=0,atol=1e-12)
    np.testing.assert_allclose(velocities(None,prepared),np.ones((1,2,1)),rtol=0,atol=1e-12)
    forced=batch.copy(); forced[0,3:,0]=[10.0,20.0]
    forced_prepared=(forced,prepared[1],prepared[2])
    np.testing.assert_allclose(predict(None,forced_prepared,1.0)[0,:,0],[0,1,2,3,11],rtol=0,atol=1e-12)

def test_green_rollout_matches_constant_scalar_j_solution():
    rate=0.5
    jacobian=lambda params,state:np.full((*state.shape[:-1],1,1),rate)
    predict,_,_,_=green_predictor(jacobian,0.1,2,2,8,_NumpyJax(),np)
    batch=np.array([[[0.0],[1.0],[0.0]]])
    prepared=(batch,np.zeros((1,2,1)),np.zeros((1,2,1)))
    expected=1.0+(10.0/rate)*(np.exp(rate*0.1)-1.0)
    np.testing.assert_allclose(predict(None,prepared,0.0)[0,2,0],expected,rtol=1e-9,atol=1e-10)
