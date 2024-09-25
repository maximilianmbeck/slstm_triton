# Maximilian Beck
import triton.language as tl
import triton
import torch
from einops import rearrange
from ..triton_utils import torch2triton_dtype, is_power_of_2

# Dimensions:
# B: batch size
# T: sequence length
# NGI: number of gates that depend on input
# NGR: number of gates that depend on recurrent state
# NH: number of heads
# DH: hidden dimension
# NS: number of states

# Note: NS dimension
# > in NS dimension the first index is the state that is used for recurrent weights


# Note on the kernel:
# we only pass the dimensions and not the stride to the kernel
# inside we compute the strides from the dimensions

# we assume for simplicity: NGR == NGI


@triton.jit
def triton_tanh(x):
    return (1.0 - tl.exp(-2.0 * x)) / (1.0 + tl.exp(-2.0 * x))


@triton.jit
def _forward_sequence_kernel(
    Wx,  # (NH, T, B, NGI * DH) (order: i f z o)
    R,  # (NH, DHin, NGR * DHout)
    b,  # (NH, NGI * DH)
    states_all,  # (NH, T+1, B, DH*NS) # idx 0 is the initial state
    gates_all,  # (NH, T, B, NGI * DH)
    # dimensions,
    T: tl.constexpr,  # sequence length
    NS: tl.constexpr,  # number of states
    B: tl.constexpr,  # batch size
    NH: tl.constexpr,  # number of heads
    DH: tl.constexpr,  # head dimension
    NGI: tl.constexpr,  # number of gates that depend on input
    NGR: tl.constexpr,  # number of gates that depend on recurrent state
    siz_B: tl.constexpr,  # the number of batches per threadblock
    OUTPUT_GATES: tl.constexpr,
    DTYPE: tl.constexpr = tl.float32,
):
    idx_b_NH, idx_b_B = tl.program_id(0), tl.program_id(1)

    # load initial h state to be used for the recurrence
    matHCtrans_initial_ptr = tl.make_block_ptr(
        base=states_all
        + idx_b_NH * NS * B * DH,
        # + 0 * B * NS * DH # time dimension
        shape=(B, NS*DH),
        strides=(NS*DH, 1),
        offsets=(idx_b_B * siz_B, 0),
        block_shape=(siz_B, NS*DH),
        order=(0, 1),
    )
    matHCtrans = tl.load(matHCtrans_initial_ptr)  # (B, NS*DH)
    tl.static_print("matHCtrans", matHCtrans)

    ## load recurrent weights and biases only once
    # load the recurrent weights
    matRtrans_ptr = tl.make_block_ptr(
        base=R + idx_b_NH * DH * NGR * DH,
        shape=(DH, NGR * DH),
        strides=(NGR * DH, 1),
        offsets=(0, 0),
        block_shape=(DH, NGR * DH),
        order=(0, 1),
    )
    matRtrans = tl.load(matRtrans_ptr)  # (DH, NGR * DH)
    tl.static_print("matRtrans", matRtrans)
    # load the biases
    vecB_ptr = b + idx_b_NH * NGI * DH + tl.arange(0, NGI * DH)
    vecB = tl.load(vecB_ptr)  # (NGI * DH,)
    tl.static_print("vecB", vecB)

    # tl.device_print("matHtrans", matHtrans)

    str_matWx_NH = T * B * NGI * DH
    str_matWx_T = B * NGI * DH

    for idx_t in range(T):
        tl.static_print("idx_t", idx_t)
        # two states hard coded
        matHCtrans_next = tl.reshape(matHCtrans, (B, DH, 2))
        matHtrans, matCtrans = tl.split(matHCtrans_next)
        tl.static_print("matHtrans", matHtrans)
        
        # load Wx
        matWxtrans_ptr = tl.make_block_ptr(
            base=Wx + idx_b_NH * str_matWx_NH + idx_t * str_matWx_T,
            shape=(B, NGI * DH),
            strides=(NGI * DH, 1),
            offsets=(idx_b_B * siz_B, 0),
            block_shape=(siz_B, NGI * DH),
            order=(0, 1),
        )
        matWxtrans = tl.load(matWxtrans_ptr)  # (B, NGI * DH)
        tl.static_print("matWxtrans", matWxtrans)

        matRhtrans = tl.dot(matHtrans, matRtrans)  # (B, NGR * DH)
        tl.static_print("matRhtrans", matRhtrans)

        # compute the gates
        matG = matWxtrans + matRhtrans + vecB[None, :]
        tl.static_print("vecG", matG)

        # pointwise operations
        # split into ibar, fbar, zbar, obar
        matG_ifzo = tl.reshape(matG, (B, DH, 2, 2))
        tl.static_print("matG_ifzo", matG_ifzo)
        vecIFbar, vecZObar = tl.split(matG_ifzo)
        vecIbar, vecFbar = tl.split(vecIFbar)
        vecZbar, vecObar = tl.split(vecZObar)
        # tl.static_print("vecIFbar", vecIFbar)
        # tl.static_print("vecIbar", vecIbar)

        # gate activations
        vecF = tl.sigmoid(vecFbar)
        vecI = tl.sigmoid(vecIbar)
        vecZ = triton_tanh(vecZbar)
        vecO = tl.sigmoid(vecObar)

        # memory cell updates
        matCtrans = vecF * matCtrans + vecI * vecZ
        matHtrans = vecO * triton_tanh(matCtrans)
        tl.static_print("matHtrans", matHtrans)

        # join the states
        matHCtrans_next = tl.join(matHtrans, matCtrans)
        matHCtrans_next = tl.reshape(matHCtrans_next, (B, NS*DH))
        tl.static_print("matCHtrans_next", matHCtrans_next)

        # store the states
        matHCtrans_ptr = tl.make_block_ptr(
            base=states_all + idx_b_NH * B * DH * NS + (idx_t + 1) * B * DH * NS,
            shape=(B, DH*NS),
            strides=(DH*NS, 1),
            offsets=(idx_b_B * siz_B, 0),
            block_shape=(siz_B, DH*NS),
            order=(0, 1),            
        )
        tl.store(matHCtrans_ptr, matHCtrans_next)

def forward_sequence(
    states_initial: torch.Tensor,  # (NS, B, NH, DH) initial states (h state, c state etc. (h state is used for recurrent weights and is always first))
    Wx: torch.Tensor,  # (T, B, NGI, NH, DH) inputs
    R: torch.Tensor,  # (NGR, NH, DHout, DHin) recurrent weights (Dout == Din == DH)
    b: torch.Tensor,  # (NH, NGI, DH) biases
    output_gates: bool = False,
    siz_B: int = 8,  # the number of batches per threadblock # TODO auto-tune
) -> tuple[
    torch.Tensor,  # (T, NS, B, NH, DH) all states
    torch.Tensor,  # (NS, B, NH, DH) last state
]:
    NS, B, NH, DH = states_initial.shape
    _, T, NGI, _, _ = Wx.shape
    NGR, _, _, _ = R.shape
    assert R.shape[1:] == (NH, DH, DH)
    assert b.shape == (NGI, NH, DH)

    assert is_power_of_2(DH)  # for the head dimension

    # TODO make empty later
    states_all = torch.ones([NH, T + 1, B, DH * NS], device=Wx.device, dtype=Wx.dtype)

    if output_gates:
        # TODO make empty later
        gates_all = torch.ones([NH, T, B, DH * NGI], device=Wx.device, dtype=Wx.dtype)
    else:
        gates_all = None

    # reshape the inputs for the kernel (they must be contiguous)
    states_initial_kshaped = rearrange(
        states_initial, "ns b nh dh -> nh b (dh ns)"
    ).contiguous()

    states_all[:, 0, :, :] = states_initial_kshaped

    Wx_kshaped = rearrange(Wx, "t b ngi nh dh -> nh t b (dh ngi)").contiguous()
    R_kshaped = rearrange(R, "ngr nh dhout dhin -> nh dhin (dhout ngr)").contiguous()
    b_kshaped = rearrange(b, "nh ngi dh -> nh (dh ngi)").contiguous()

    # call the kernel
    num_b_B = triton.cdiv(B, siz_B)

    grid = (NH, num_b_B)
    print("grid", grid)
    _forward_sequence_kernel[grid](
        Wx=Wx_kshaped,
        R=R_kshaped,
        b=b_kshaped,
        states_all=states_all,
        gates_all=gates_all,
        T=T,
        NS=NS,
        B=B,
        NH=NH,
        DH=DH,
        NGI=NGI,
        NGR=NGR,
        siz_B=siz_B,
        OUTPUT_GATES=output_gates,
        DTYPE=torch2triton_dtype(Wx.dtype),
    )

    states_out = rearrange(states_all, "nh t b (ns dh) -> t ns b nh dh", ns=NS, dh=DH)

    if output_gates:
        gates_out = rearrange(
            gates_all, "nh t b (dh ngi) -> t ngi b nh dh", ngi=NGI, dh=DH
        )
        return (states_out[0:], states_out[-1]), gates_out
    else:
        return states_out, states_out[-1]
