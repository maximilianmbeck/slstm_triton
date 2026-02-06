import torch

# From Fede:
def slstm_threestate_prop_pointwise_fw(
    Wx: torch.Tensor,  # (B, 4, NH, D) inputs (i, f, z, o)
    Rh: torch.Tensor,  # (B, 4, NH, D) hidden states times recurrent weights (i, f, z, o)
    b: torch.Tensor,  # (4, NH, D) biases
    states: torch.Tensor,  # (3, B, NH, D) states (h, c, n) ## Note: no m state
) -> tuple[
    torch.Tensor,  # (3, B, NH, D) new states (h, c, n)
    torch.Tensor,  # (4, B, NH, D) gates (i, f, z, o)
]:
    gatesbar = Wx + Rh + b[None, :]

    ibar, fbar, zbar, obar = gatesbar.unbind(dim=1) # (B, NH, D)

    h, r, n = states.unbind(dim=0) # (B, NH, D)

    logfpluslogn = torch.nn.functional.logsigmoid(fbar) + n

    m = torch.maximum(logfpluslogn, ibar)
    
    f = torch.exp(logfpluslogn - m)
    i = torch.exp(ibar - m)
    z = torch.tanh(zbar)
    o = torch.sigmoid(obar)

    r_next = (f * r + i * z) / (f + i)
    n_next = m + torch.log(f + i)

    h_next = o * r_next

    states_next = torch.stack((h_next, r_next, n_next), dim=0)
    gates_next = torch.stack((ibar, fbar, z, o), dim=0) # Note: we store ibar and fbar for backward

    return states_next, gates_next

# V1 and V2 differ in the way the c state is represented (r vs cbar)
# the outputs are actually identical (up to numerical differences)
def slstm_threestate_v1_pointwise_fw(
    Wx: torch.Tensor,  # (B, 4, NH, D) inputs (i, f, z, o)
    Rh: torch.Tensor,  # (B, 4, NH, D) hidden states times recurrent weights (i, f, z, o)
    b: torch.Tensor,  # (4, NH, D) biases
    states: torch.Tensor,  # (3, B, NH, D) states (h, c, n) ## Note: no m state
) -> tuple[
    torch.Tensor,  # (3, B, NH, D) new states (h, c, n)
    torch.Tensor,  # (4, B, NH, D) gates (i, f, z, o)
]:
    gatesbar = Wx + Rh + b[None, :]

    ibar, fbar, zbar, obar = gatesbar.unbind(dim=1) # (B, NH, D)

    h, r, n = states.unbind(dim=0) # (B, NH, D)

    if torch.all(n == 0.0):
        logfpluslogn = torch.nn.functional.logsigmoid(fbar)
    else:
        logfpluslogn = torch.nn.functional.logsigmoid(fbar) + torch.log(n)

    m = torch.maximum(logfpluslogn, ibar)

    i = torch.exp(ibar - m)
    z = torch.tanh(zbar)
    o = torch.sigmoid(obar)

    n_next = torch.exp(logfpluslogn - m) + i

    r_next = (torch.exp(logfpluslogn - m) * r + i * z) / n_next

    h_next = o * r_next

    states_next = torch.stack((h_next, r_next, n_next), dim=0)
    gates_next = torch.stack((ibar, fbar, z, o), dim=0) # Note: we store ibar and fbar for backward

    return states_next, gates_next

def slstm_threestate_v2_pointwise_fw(
    Wx: torch.Tensor,  # (B, 4, NH, D) inputs (i, f, z, o)
    Rh: torch.Tensor,  # (B, 4, NH, D) hidden states times recurrent weights (i, f, z, o)
    b: torch.Tensor,  # (4, NH, D) biases
    states: torch.Tensor,  # (3, B, NH, D) states (h, cbar, n) ## Note: no m state
) -> tuple[
    torch.Tensor,  # (3, B, NH, D) new states (h, cbar, n)
    torch.Tensor,  # (4, B, NH, D) gates (i, f, z, o)
]:
    gatesbar = Wx + Rh + b[None, :]

    ibar, fbar, zbar, obar = gatesbar.unbind(dim=1) # (B, NH, D)

    h, cbar, n = states.unbind(dim=0) # (B, NH, D)

    # Note: n should actually never be negative, because n is in logspace and we always add positive contributions
    if torch.any(n < 0.0):
        raise ValueError("sLSTM threestate forward: n state has negative values, which can lead to NaNs.")
    
    # Note: There is a failure case if the initial n state is initialized to zeros
    if torch.all(n == 0.0):
        n = torch.ones_like(n)   # to avoid NaNs in the first step, when we start with initial state == 0

    
    logfpluslogn = torch.nn.functional.logsigmoid(fbar) + torch.log(n)

    m = torch.maximum(logfpluslogn, ibar)

    i = torch.exp(ibar - m)
    z = torch.tanh(zbar)
    o = torch.sigmoid(obar)

    r = cbar / n

    n_next = torch.exp(logfpluslogn - m) + i

    cbar_next = (torch.exp(logfpluslogn - m) * r + i * z)

    h_next = o * cbar_next / n_next

    states_next = torch.stack((h_next, cbar_next, n_next), dim=0)
    gates_next = torch.stack((ibar, fbar, z, o), dim=0) # Note: we store ibar and fbar for backward

    return states_next, gates_next

# Note this is only experimental:
def slstm_threestate_v1_nomax_pointwise_fw(
    Wx: torch.Tensor,  # (B, 4, NH, D) inputs (i, f, z, o)
    Rh: torch.Tensor,  # (B, 4, NH, D) hidden states times recurrent weights (i, f, z, o)
    b: torch.Tensor,  # (4, NH, D) biases
    states: torch.Tensor,  # (3, B, NH, D) states (h, c, n) ## Note: no m state
) -> tuple[
    torch.Tensor,  # (3, B, NH, D) new states (h, c, n)
    torch.Tensor,  # (4, B, NH, D) gates (i, f, z, o)
]:
    gatesbar = Wx + Rh + b[None, :]

    ibar, fbar, zbar, obar = gatesbar.unbind(dim=1) # (B, NH, D)

    h, r, n = states.unbind(dim=0) # (B, NH, D)

    if torch.all(n == 0.0):
        logfpluslogn = torch.nn.functional.logsigmoid(fbar)
    else:
        logfpluslogn = torch.nn.functional.logsigmoid(fbar) + torch.log(n)    

    f = torch.exp(logfpluslogn)

    i = torch.exp(ibar)
    z = torch.tanh(zbar)
    o = torch.sigmoid(obar)

    n_next = f * n + i

    r_next = (f * r + i * z) / n_next

    h_next = o * r_next

    states_next = torch.stack((h_next, r_next, n_next), dim=0)
    gates_next = torch.stack((ibar, fbar, z, o), dim=0) # Note: we store ibar and fbar for backward

    return states_next, gates_next

def slstm_threestate_v2_nomax_pointwise_fw(
    Wx: torch.Tensor,  # (B, 4, NH, D) inputs (i, f, z, o)
    Rh: torch.Tensor,  # (B, 4, NH, D) hidden states times recurrent weights (i, f, z, o)
    b: torch.Tensor,  # (4, NH, D) biases
    states: torch.Tensor,  # (3, B, NH, D) states (h, cbar, n) ## Note: no m state
) -> tuple[
    torch.Tensor,  # (3, B, NH, D) new states (h, cbar, n)
    torch.Tensor,  # (4, B, NH, D) gates (i, f, z, o)
]:
    gatesbar = Wx + Rh + b[None, :]

    ibar, fbar, zbar, obar = gatesbar.unbind(dim=1) # (B, NH, D)

    h, cbar, n = states.unbind(dim=0) # (B, NH, D)

    f = torch.sigmoid(fbar)
    i = torch.exp(ibar)
    z = torch.tanh(zbar)
    o = torch.sigmoid(obar)

    if torch.all(n == 0.0):
        n = torch.ones_like(n)   # to avoid NaNs in the first step, when we start with initial state == 0

    r = cbar / n

    n_next = f * n + i

    cbar_next = (f * r + i * z)

    h_next = o * cbar_next / n_next

    states_next = torch.stack((h_next, cbar_next, n_next), dim=0)
    gates_next = torch.stack((ibar, fbar, z, o), dim=0) # Note: we store ibar and fbar for backward

    return states_next, gates_next
