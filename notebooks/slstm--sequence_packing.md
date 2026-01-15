```python
%load_ext autoreload
%autoreload 2

import sys

sys.path.append("..")
from maxflashrnn.torch.fw import forward_sequence, slstm_pointwise_fw

import torch
torch.set_printoptions(linewidth=300, threshold=100000)
```

# sLSTM Sequence Packing - Proof of Concept

In this notebook, we implement the attempt to enable sequence packing similar to the mLSTM. 

This should proof the numerics.

We assume we have two time series of length 3 in the batch and mark the begin of each time series with bos, i.e. the overal sequence is 2 * (3+1) = 8

We begin by defining the input shapes:


```python
device = "cuda"
dtype = torch.float32
TGT_DTYPE = torch.float32
# Input parameters
B = 1    # batch size
T = 8   # sequence length # -> two sequences of lengths 3 including one bos at the beginning
NH = 1 #1 #4      # number of heads
D = 2    # input/hidden (embedding) dimension

# Defined by sLSTM
NG = 4      # number of gates (NGI == NGR)
NS = 4      # number of states (h, c, n, m)

```

We initialize the inputs, recurrent weights and biases randomly and set the initial states to arbitrary values:

Observe that the initial state value does not have an impact on the first (and also the second) time series because of the gate reset at the bos input. 

This means that with sequence packing enabled we cannot learn the initial state, but instead always start from a initial state initialized to zero.


```python
torch.manual_seed(0)
Wx = torch.randn([B, T, NG, NH, D], device=device, dtype=dtype) # gate order (NG): i, f, z, o
R = torch.randn([NG, NH, D, D], device=device, dtype=dtype) / (D ** 0.5) # gate order (NG): i, f, z, o
b = torch.randn([NG, NH, D], device=device, dtype=dtype)
states_initial = torch.randn([NS, B, NH, D], device=device, dtype=dtype) # state order (NS): h, c, n, m
states_initial[0, :, :, :] = 3.0 # TODO: play with this and observe that the initial state does not state
states_initial[1, :, :, :] = 6.0
states_initial[2, :, :, :] = 3.0
states_initial[3, :, :, :] = 2.0
```


```python
# Wx_mpt_ag = Wx.clone().to(TGT_DTYPE).detach().requires_grad_(True)
R_mpt_ag = R.clone().to(TGT_DTYPE).detach().requires_grad_(True)
b_mpt_ag = b.clone().to(TGT_DTYPE).detach().requires_grad_(True)
states_initial_mpt_ag = states_initial.clone().to(TGT_DTYPE).detach().requires_grad_(True)
```

We mark the beginning of the time series in the sequence:


```python
# we assume 
# beginning of sequence
bos0 = 0
bos1 = 4 # int(0.6 * T)

big_negative = -1e9 # TODO: play with this value and observe the impact on the influence of the changed first series on the second
bos0, bos1
```




    (0, 4)



## Step 1: Compute the reference output (the h-states) for the two time series

Here we now do the "magic" (it's actually not much magic), and reset the gates at the beginning of each time series. 
We reset the cell states at bos tokens, by setting the forget, input and output gate to zero.
Note that the preactivation is defined as gate_preact = Wx + Rh + b. 

By setting the pre-activation term Wx, which is exposed in our xLSTM and sLSTM implementation to a large negative value. Then in this case this term will dominate the overall gate preactivation value, regardless of Rh and b.

In the model implementation this has to be done depending on the current batch and sequence in the batch in the forward pass of the sLSTM during training. 
The transformer equivalent is the attention mask. 

So what we need to pass to the forward pass of the sLSTM is the "gate reset mask" (in this case [bos0, bos1]).


```python
Wx_with_reset = Wx.clone()
Wx_with_reset[:, [bos0, bos1], 0, :, :] = big_negative  # also reset the input gate
Wx_with_reset[:, [bos0, bos1], 1, :, :] = big_negative  # reset the forget gate
Wx_with_reset[:, [bos0, bos1], 3, :, :] = big_negative  # also reset the output gate
Wx_with_reset = Wx_with_reset.to(TGT_DTYPE).detach().requires_grad_(True)
```

We compute the reference outputs with the sLSTM:


```python
(h_mpt_ag, hlast_mpt_ag), gates_mpt_ag = forward_sequence(
    states_initial=states_initial_mpt_ag,
    Wx=Wx_with_reset,
    R=R_mpt_ag,
    b=b_mpt_ag,
    forward_pointwise=slstm_pointwise_fw,
    output_gates_and_states_initial=True,
)
h_mpt_ag.shape, hlast_mpt_ag.shape, gates_mpt_ag.shape
```




    (torch.Size([9, 4, 1, 1, 2]),
     torch.Size([4, 1, 1, 2]),
     torch.Size([8, 4, 1, 1, 2]))




```python
Wx_with_reset.shape, gates_mpt_ag.shape
```




    (torch.Size([1, 8, 4, 1, 2]), torch.Size([8, 4, 1, 1, 2]))



We observe at index 0 and 4 that the forget gate pre-activation is a large negative value, as we intended with the resets above:


```python
gates_mpt_ag[:, 1, :, :, :]
```




    tensor([[[[-1.0000e+09, -1.0000e+09]]],
    
    
            [[[-2.1644e+00,  2.3922e+00]]],
    
    
            [[[ 9.9992e-01,  1.5286e+00]]],
    
    
            [[[ 1.0508e+00,  1.0147e+00]]],
    
    
            [[[-1.0000e+09, -1.0000e+09]]],
    
    
            [[[ 1.1415e+00,  8.3910e-01]]],
    
    
            [[[ 4.4400e-02, -1.4760e-01]]],
    
    
            [[[-8.9067e-01,  1.2569e+00]]]], device='cuda:0', grad_fn=<SelectBackward0>)



As a check we compute the actual forget gate values of the sLSTM with f = exp(log(sigmoid(f_preact))), where we ignore the max states because we we choose big_negative such that Wfx is orders of magnitude smaller (big negative values) than the other terms in the forget gate pre-activation.

We observe that -- as expected -- the forget gate value is (close to) zero.

As an exercise you can play with the big_negative value and observe its effects on the forget gate value:


```python
torch.exp(torch.nn.functional.logsigmoid(gates_mpt_ag[:, 1, :, :, :]))
```




    tensor([[[[0.0000, 0.0000]]],
    
    
            [[[0.1030, 0.9162]]],
    
    
            [[[0.7310, 0.8218]]],
    
    
            [[[0.7409, 0.7339]]],
    
    
            [[[0.0000, 0.0000]]],
    
    
            [[[0.7580, 0.6983]]],
    
    
            [[[0.5111, 0.4632]]],
    
    
            [[[0.2910, 0.7785]]]], device='cuda:0', grad_fn=<ExpBackward0>)



Here we show the output of the sLSTM cell (more specifically the h-state) and observe that the output at the bos indices is indeed 0. 

Note that, we here have a sequence of T+1 since the 3.0 in this case is the initial state, which does not affect the time series actually (Play with this to verify this for yourself):


```python
h_mpt_ag[:, 0, :, :, :]
```




    tensor([[[[ 3.0000,  3.0000]]],
    
    
            [[[ 0.0000,  0.0000]]],
    
    
            [[[ 0.3517, -0.4648]]],
    
    
            [[[-0.1585, -0.3229]]],
    
    
            [[[-0.2462, -0.5824]]],
    
    
            [[[-0.0000, -0.0000]]],
    
    
            [[[-0.0287,  0.2837]]],
    
    
            [[[ 0.3371, -0.2923]]],
    
    
            [[[ 0.3237, -0.1568]]]], device='cuda:0', grad_fn=<SelectBackward0>)



## Step 2: Perturb the inputs in the first sequence and check that the second sequence outputs do not change!

Now in the second step, we ensure that changes in the inputs of the time steps before bos do not affect the outputs at or after bos
e.g. changes in the first time series do not affect the second time series after bos.

For this we perturb the inputs to the first time series, manually:


```python
# Now we check that changes in the inputs of the time steps before bos do not affect the outputs at or after bos
# e.g. changes in the first time series do not affect the second time series after bos
Wx_perturbed = Wx.clone()

# perturb two time steps before bos
# Wx_perturbed[:, bos1 - 1, :, :, :] += 10.0
Wx_perturbed[: , bos1 - 2, :, :, :] += -10.0

```

Again, we reset cell state at bos, by setting the forget gate to zero (by setting the pre-activation to a large negative value). 

As an exercise play with these lines by commenting some out and observe the effect on the outputs at and after bos:


```python
Wx_perturbed[:, [bos0, bos1], 1, :, :] = big_negative  # reset the forget gate
Wx_perturbed[:, [bos0, bos1], 0, :, :] = big_negative  # also reset the input gate
Wx_perturbed[:, [bos0, bos1], 3, :, :] = big_negative  # also reset the output gate

Wx_perturbed = Wx_perturbed.to(TGT_DTYPE).detach().requires_grad_(True)
(h_perturbed_mpt_ag, hlast_perturbed_mpt_ag), gates_perturbed_mpt_ag = forward_sequence(
    states_initial=states_initial_mpt_ag,
    Wx=Wx_perturbed,
    R=R_mpt_ag,
    b=b_mpt_ag,
    forward_pointwise=slstm_pointwise_fw,
    output_gates_and_states_initial=True,
)

```


```python
Wx_perturbed[:, :, 0, :, :]
```




    tensor([[[[-1.0000e+09, -1.0000e+09]],
    
             [[-1.0745e+00, -3.6314e-01]],
    
             [[-1.0127e+01, -8.7831e+00]],
    
             [[ 6.9690e-02, -7.4066e-03]],
    
             [[-1.0000e+09, -1.0000e+09]],
    
             [[ 1.4121e-02,  4.5320e-01]],
    
             [[-1.8364e-01,  3.8239e-01]],
    
             [[-5.4994e-01, -3.2309e-01]]]], device='cuda:0', grad_fn=<SelectBackward0>)



Similar as above, we observe the forgetgate preactivation values at the bos tokens have the large negative values:


```python
gates_perturbed_mpt_ag[:, 1, :, :, :]
```




    tensor([[[[-1.0000e+09, -1.0000e+09]]],
    
    
            [[[-2.1644e+00,  2.3922e+00]]],
    
    
            [[[-9.0001e+00, -8.4714e+00]]],
    
    
            [[[ 1.4035e+00,  8.1450e-01]]],
    
    
            [[[-1.0000e+09, -1.0000e+09]]],
    
    
            [[[ 1.1415e+00,  8.3910e-01]]],
    
    
            [[[ 4.4400e-02, -1.4760e-01]]],
    
    
            [[[-8.9067e-01,  1.2569e+00]]]], device='cuda:0', grad_fn=<SelectBackward0>)



Observe the h-states at the output (we exclude the initial state with 1:) of bos indices are 0:


```python
h_perturbed_mpt_ag[1:, 0, :, :, :]
```




    tensor([[[[ 0.0000e+00,  0.0000e+00]]],
    
    
            [[[ 3.5165e-01, -4.6483e-01]]],
    
    
            [[[-1.9582e-05, -2.0248e-05]]],
    
    
            [[[ 2.1133e-02, -5.3076e-01]]],
    
    
            [[[-0.0000e+00, -0.0000e+00]]],
    
    
            [[[-2.8739e-02,  2.8368e-01]]],
    
    
            [[[ 3.3708e-01, -2.9232e-01]]],
    
    
            [[[ 3.2366e-01, -1.5678e-01]]]], device='cuda:0', grad_fn=<SelectBackward0>)



We observe that the outputs of the second sequence do not change (only the outputs at and after the perturbation of the first time series):


```python
h_mpt_ag[1:, 0, :, :, :] - h_perturbed_mpt_ag[1:, 0, :, :, :]
```




    tensor([[[[ 0.0000,  0.0000]]],
    
    
            [[[ 0.0000,  0.0000]]],
    
    
            [[[-0.1585, -0.3229]]],
    
    
            [[[-0.2673, -0.0516]]],
    
    
            [[[ 0.0000,  0.0000]]],
    
    
            [[[ 0.0000,  0.0000]]],
    
    
            [[[ 0.0000,  0.0000]]],
    
    
            [[[ 0.0000,  0.0000]]]], device='cuda:0', grad_fn=<SubBackward0>)



### Conclusion:

We have demonstrated how we can enable sequence packing when training sLSTM (or LSTM) models, by inserting bos tokens at the beginning of each sequence in the batch and resetting the input, forget and output gate at these bos token positions.

In our numerical example, changes of the first sequence do not affect the outputs of the second sequence. This means both sequence are independent and do not interact in training, which is exactly what we want in sequence packing.

#### Main difference to mLSTM:
In case of the mLSTM we use end of document tokens instead of bos tokens. However, the difference is rather in how we interpret it. 

The sLSTM will never see the end of document (or bos) token. In the mLSTM we reset only the forget gate after the end of sequence token. In this way the mLSTM can still predict the eod tokens as it sees them during training.

## End-to-End testcase for checking independence

We finally show an end-to-end test case implementation to check indpendence of the time series separated by a bos token.

After you have implemented sequence packing for the sLSTM in our training script you should write a test similar to this one, where you replace the forward_sequence() call by a call to the model and do the Wx resets within the sLSTM layer in the model.


```python
def test_slstm_sequence_packing():
    device = "cuda"
    dtype = torch.float32
    TGT_DTYPE = torch.float32
    # Input parameters
    B = 1  # batch size
    T = 8  # sequence length # -> two sequences of lengths 3 including one bos at the beginning
    NH = 1  # 1 #4      # number of heads
    D = 2  # input/hidden (embedding) dimension

    # Defined by sLSTM
    NG = 4  # number of gates (NGI == NGR)
    NS = 4  # number of states (h, c, n, m)

    torch.manual_seed(0)
    Wx = torch.randn(
        [B, T, NG, NH, D], device=device, dtype=dtype
    )  # gate order (NG): i, f, z, o
    R = torch.randn([NG, NH, D, D], device=device, dtype=dtype) / (
        D**0.5
    )  # gate order (NG): i, f, z, o
    b = torch.randn([NG, NH, D], device=device, dtype=dtype)
    states_initial = torch.randn(
        [NS, B, NH, D], device=device, dtype=dtype
    )  # state order (NS): h, c, n, m

    boss = [0, 4]  # beginning of sequences
    big_negative = -1e9

    # Step 1:
    R_mpt_ag = R.clone().to(TGT_DTYPE).detach().requires_grad_(True)
    b_mpt_ag = b.clone().to(TGT_DTYPE).detach().requires_grad_(True)
    states_initial_mpt_ag = (
        states_initial.clone().to(TGT_DTYPE).detach().requires_grad_(True)
    )

    Wx_with_reset = Wx.clone()
    Wx_with_reset[:, boss, 0, :, :] = big_negative  # also reset the input gate
    Wx_with_reset[:, boss, 1, :, :] = big_negative  # reset the forget gate
    Wx_with_reset[:, boss, 3, :, :] = big_negative  # also reset the output gate
    Wx_with_reset = Wx_with_reset.to(TGT_DTYPE).detach().requires_grad_(True)

    (h_mpt_ag, hlast_mpt_ag), gates_mpt_ag = forward_sequence(
        states_initial=states_initial_mpt_ag,
        Wx=Wx_with_reset,
        R=R_mpt_ag,
        b=b_mpt_ag,
        forward_pointwise=slstm_pointwise_fw,
        output_gates_and_states_initial=True,
    )

    # Step 2: perturb inputs before bos
    Wx_perturbed = Wx.clone()
    Wx_perturbed[:, boss[1] - 2, :, :, :] += -10.0

    Wx_perturbed[:, boss, 0, :, :] = big_negative  # also reset the input gate
    Wx_perturbed[:, boss, 1, :, :] = big_negative  # reset the forget gate
    Wx_perturbed[:, boss, 3, :, :] = big_negative  # also reset the output gate
    Wx_perturbed = Wx_perturbed.to(TGT_DTYPE).detach().requires_grad_(True)

    (h_perturbed_mpt_ag, hlast_perturbed_mpt_ag), gates_perturbed_mpt_ag = (
        forward_sequence(
            states_initial=states_initial_mpt_ag,
            Wx=Wx_perturbed,
            R=R_mpt_ag,
            b=b_mpt_ag,
            forward_pointwise=slstm_pointwise_fw,
            output_gates_and_states_initial=True,
        )
    )

    # make sure the h states at and after bos are unchanged
    # state order (NS): h, c, n, m (hence index 0)
    # We add +1 to the bos index to account for the initial state which is at index 0
    print("Asserting that outputs at and after bos are unchanged... (e.g. the difference is zero)")
    print(h_mpt_ag[boss[1]+1:, 0, :, :, :] - h_perturbed_mpt_ag[boss[1]+1:, 0, :, :, :])
    assert torch.allclose(
        h_mpt_ag[boss[1]+1:, 0, :, :, :], h_perturbed_mpt_ag[boss[1]+1:, 0, :, :, :]
    ), "Outputs at and after bos changed due to perturbations before bos"

    # Step 3: (optional) compute gradients to verify that the gradients at on the first series are not affected by 
    # computing the loss on the second series
    loss = h_mpt_ag[boss[1]+1:, 0, :, :, :].sum()
    loss.backward()
    print("Gradient wrt Wx_with_reset at first time series:")
    print(Wx_with_reset.grad[:, 1:3, 0:4, :, :])
    assert torch.allclose(Wx_with_reset.grad[:, 1:3, 0:4, :, :], torch.zeros_like(Wx_with_reset.grad[:, 1:3, 0:4, :, :]))
    

test_slstm_sequence_packing()
```

    Asserting that outputs at and after bos are unchanged... (e.g. the difference is zero)
    tensor([[[[0., 0.]]],
    
    
            [[[0., 0.]]],
    
    
            [[[0., 0.]]],
    
    
            [[[0., 0.]]]], device='cuda:0', grad_fn=<SubBackward0>)
    Gradient wrt Wx_with_reset at first time series:
    tensor([[[[[0., 0.]],
    
              [[0., 0.]],
    
              [[0., 0.]],
    
              [[0., 0.]]],
    
    
             [[[0., 0.]],
    
              [[0., 0.]],
    
              [[0., 0.]],
    
              [[0., 0.]]]]], device='cuda:0')



```python

```
